"""Train the wave model for one or more locations and measure it on a year it never saw.

Run:  python train.py --all
      python train.py --location san-diego
Saves: models/<location>.joblib, reports/<location>/metrics.json and charts.

Two fits per location:
  1. a held-out fit: trained on every usable year EXCEPT the test year, then scored on
     that year. These are the accuracy numbers we report.
  2. the shipped model: refit on every usable hour, including the test year, so it
     learns from as much data as possible. (Use --no-refit to skip this.)
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from common import (FEATURE_GROUPS, FEATURES, ROOT, SHAPES, build_features, choose_test_year,
                    dataset_path, deep_water_wavelength, iribarren, model_path, report_dir,
                    shape_from_iribarren)
from locations import LOCATIONS, get_location

RANGE_Q = (0.05, 0.95)  # "likely range" = middle 90% of outcomes
STEEP_Q = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
DEFAULT_PARAMS = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200,
                      l2_regularization=1.0)


def load_params() -> dict:
    """Model settings found by tune.py (falls back to sensible defaults)."""
    path = ROOT / "tuned_params.json"
    return json.loads(path.read_text()) if path.exists() else dict(DEFAULT_PARAMS)


def fit(X, y, params, quantile=None):
    p = dict(params, random_state=0)
    if quantile is not None:
        p.update(loss="quantile", quantile=quantile)
    return HistGradientBoostingRegressor(**p).fit(X, y)


def fit_all(X, height, period, log_steep, params) -> dict:
    models = {"height": {"mean": fit(X, height, params)}, "period": {"mean": fit(X, period, params)},
              "log_steepness": {}}
    for q in RANGE_Q:
        models["height"][q] = fit(X, height, params, quantile=q)
        models["period"][q] = fit(X, period, params, quantile=q)
    for q in STEEP_Q:
        models["log_steepness"][q] = fit(X, log_steep, params, quantile=q)
    return models


def shape_probabilities(steep_quantiles: np.ndarray, slope: float) -> np.ndarray:
    """P(spilling), P(plunging), P(surging) from predicted quantiles of log-steepness.

    Breaker type depends on steepness through the Iribarren number, so each shape is a
    range of steepness: plunging when slope/3.3 < sqrt(steepness) < slope/0.5, and so on.
    """
    def cdf(threshold):
        return np.array([np.interp(threshold, row, STEEP_Q, left=0.0, right=1.0)
                         for row in np.atleast_2d(steep_quantiles)])
    below_plunge = cdf(2 * np.log(slope / 0.5))   # steepness low enough to plunge
    below_surge = cdf(2 * np.log(slope / 3.3))    # steepness low enough to surge
    return np.column_stack([1 - below_plunge, below_plunge - below_surge, below_surge])


def grouped_importance(model, X, y, metric, rng):
    """How much worse the model gets when one input group is scrambled."""
    base = metric(y, model.predict(X))
    out = {}
    for group, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(3):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]
            drops.append(base - metric(y, model.predict(Xp)))
        out[group] = float(np.mean(drops))
    return out


def train_location(key: str, refit: bool = True) -> dict:
    t0 = time.time()
    loc = get_location(key)
    params = load_params()
    data = pd.read_csv(dataset_path(key), index_col=0, parse_dates=True)
    X = build_features(data, loc.facing)
    height, period = data["wvht"], data["dpd"]
    log_steep = np.log(height / deep_water_wavelength(period))

    # a wave height of (nearly) zero is a sensor fault, and it would make log-steepness infinite
    usable = (height > 0.05) & period.notna() & np.isfinite(log_steep) & X[["wspd", "wtmp"]].notna().all(axis=1)
    test_year = choose_test_year(data)
    train = usable & (data.index.year != test_year)
    test = usable & (data.index.year == test_year)
    Xtr, Xte = X[train], X[test]
    years_used = sorted(set(data.index[usable].year))
    print(f"[{key}] {usable.sum():,} usable hours over {len(years_used)} years "
          f"({years_used[0]}-{years_used[-1]}); testing on {test_year} ({test.sum():,} hours)", flush=True)

    held = fit_all(Xtr, height[train], period[train], log_steep[train], params)
    print(f"[{key}] held-out models trained ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- evaluation on the held-out year ----------------
    metrics = {"location": key, "name": loc.name, "buoy": loc.buoy, "tide_station": loc.tide_station,
               "test_year": int(test_year), "train_hours": int(train.sum()), "test_hours": int(test.sum()),
               "years_used": [years_used[0], years_used[-1]], "n_years": len(years_used),
               "model_params": params}
    preds = {}
    for name, y in (("height", height), ("period", period)):
        yt = y[test].values
        p = held[name]["mean"].predict(Xte)
        lo, hi = (held[name][q].predict(Xte) for q in RANGE_Q)
        baseline = np.full_like(yt, y[train].mean())
        preds[name] = (p, lo, hi)
        metrics[name] = {
            "mae": round(float(mean_absolute_error(yt, p)), 3),
            "baseline_mae_always_average": round(float(mean_absolute_error(yt, baseline)), 3),
            "r2": round(float(r2_score(yt, p)), 3),
            "range_90pct_coverage": round(float(np.mean((yt >= lo) & (yt <= hi))), 3),
        }
    # how the model treats the biggest waves (the weak spot of any averaging model)
    yt, p = height[test].values, preds["height"][0]
    big = yt >= np.quantile(height[train], 0.95)
    metrics["height"]["big_wave_threshold_m"] = round(float(np.quantile(height[train], 0.95)), 2)
    metrics["height"]["big_waves_avg_actual_m"] = round(float(yt[big].mean()), 2)
    metrics["height"]["big_waves_avg_predicted_m"] = round(float(p[big].mean()), 2)

    steep_q = np.sort(np.column_stack([held["log_steepness"][q].predict(Xte) for q in STEEP_Q]), axis=1)
    probs = shape_probabilities(steep_q, loc.slope)
    actual_shape = shape_from_iribarren(iribarren(height[test], period[test], loc.slope)).astype(str)
    is_plunging = (actual_shape == "plunging").astype(int)
    train_rate = float(np.mean(shape_from_iribarren(iribarren(height[train], period[train], loc.slope)) == "plunging"))
    shape = {"beach_slope": loc.slope,
             "actual_share": {s: round(float(np.mean(actual_shape == s)), 3) for s in SHAPES},
             "plunging_brier": round(float(np.mean((probs[:, 1] - is_plunging) ** 2)), 4),
             "plunging_brier_baseline": round(float(np.mean((train_rate - is_plunging) ** 2)), 4),
             "plunging_hit_rate_overall": round(float(is_plunging.mean()), 3)}
    if 0 < is_plunging.sum() < len(is_plunging):
        shape["plunging_auc"] = round(float(roc_auc_score(is_plunging, probs[:, 1])), 3)
        shape["plunging_hit_rate_top10pct"] = round(
            float(is_plunging[probs[:, 1] >= np.quantile(probs[:, 1], 0.9)].mean()), 3)
    metrics["shape"] = shape

    rng = np.random.default_rng(0)
    metrics["importance_r2_drop"] = {
        "height": grouped_importance(held["height"]["mean"], Xte, height[test].values, r2_score, rng),
        "period": grouped_importance(held["period"]["mean"], Xte, period[test].values, r2_score, rng),
    }

    # ---------------- the shipped model: every usable hour ----------------
    if refit:
        models = fit_all(X[usable], height[usable], period[usable], log_steep[usable], params)
        print(f"[{key}] final models refit on all {usable.sum():,} hours ({time.time() - t0:.0f}s)", flush=True)
    else:
        models = held
    metrics["shipped_model_trained_on_all_hours"] = bool(refit)

    # values the prediction tool uses when you leave optional inputs out
    fit_rows = usable if refit else train
    gust = (data.loc[fit_rows, "gst"] / data.loc[fit_rows, "wspd"]).replace(np.inf, np.nan)
    defaults = {
        "tide_rate_abs_median": float(X.loc[fit_rows, "tide_rate"].abs().median()),
        "tide_range_median": float(X.loc[fit_rows, "tide_range"].median()),
        "gust_ratio_median": float(gust[data.loc[fit_rows, "wspd"] > 3].median()),
        # the range of conditions the model was trained on; predict.py warns outside it
        "train_range": {
            "wind_ms": [float(data.loc[fit_rows, "wspd"].min()), float(data.loc[fit_rows, "wspd"].max())],
            "tide_m": [float(data.loc[fit_rows, "tide_m"].min()), float(data.loc[fit_rows, "tide_m"].max())],
            "wtmp_c": [float(data.loc[fit_rows, "wtmp"].min()), float(data.loc[fit_rows, "wtmp"].max())],
        },
    }
    bundle = {"models": models, "features": FEATURES, "steep_quantiles": STEEP_Q, "range_quantiles": RANGE_Q,
              "defaults": defaults, "metrics": metrics, "location": key, "name": loc.name,
              "buoy": loc.buoy, "tide_station": loc.tide_station, "facing": loc.facing, "slope": loc.slope}
    model_path(key).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path(key), compress=3)
    out = report_dir(key)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    make_charts(key, loc.name, data.index[test], height[test].values, preds["height"], metrics, test_year)
    print(f"[{key}] done in {time.time() - t0:.0f}s: height MAE {metrics['height']['mae']} m "
          f"(baseline {metrics['height']['baseline_mae_always_average']}), R2 {metrics['height']['r2']}, "
          f"90%-range coverage {metrics['height']['range_90pct_coverage']}", flush=True)
    return metrics


def make_charts(key, name, times, actual, height_pred, metrics, test_year) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    BLUE, ORANGE = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    out = report_dir(key)

    # 1) The three stormiest months of the test year: measured vs predicted wave height
    p, lo, hi = height_pred
    frame = pd.DataFrame({"actual": actual, "pred": p, "lo": lo, "hi": hi}, index=times)
    monthly = frame["actual"].groupby(frame.index.month).mean()
    start = int(monthly.rolling(2).mean().shift(-1).idxmax())      # windiest-looking two-month stretch
    start = min(start, 11)
    window = frame[(frame.index.month >= start) & (frame.index.month <= start + 1)].asfreq("h")
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    ax.fill_between(window.index, window["lo"], window["hi"], color=ORANGE, alpha=0.18, linewidth=0,
                    label="Predicted likely range (90% of outcomes)")
    ax.plot(window.index, window["actual"], color=BLUE, linewidth=1.6, label="Measured by buoy")
    ax.plot(window.index, window["pred"], color=ORANGE, linewidth=1.6, label="Predicted from wind, tide, water temp")
    last = window.dropna().index[-1]
    ax.annotate("Measured", (last, window.loc[last, "actual"]), xytext=(6, 4), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.annotate("Predicted", (last, window.loc[last, "pred"]), xytext=(6, -6), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.set_title(f"Wave height, {window.index[0]:%b}–{window.index[-1]:%b} {test_year}: measured vs predicted "
                 f"({name})", loc="left", fontsize=11, color=INK)
    ax.set_ylabel("Significant wave height (m)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.35)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2, ncol=1)
    h = metrics["height"]
    fig.text(0.01, 0.01, f"Held-out year (not used in training). Typical error {h['mae']:.2f} m vs "
             f"{h['baseline_mae_always_average']:.2f} m for always guessing the average. Gaps = buoy outages.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "height_measured_vs_predicted.png")
    plt.close(fig)

    # 2) What the model leans on, by input group
    imp = metrics["importance_r2_drop"]
    labels = {"wind": "Wind", "tide": "Tide", "water_temp": "Water temperature"}
    groups = list(labels)
    top = max(0.05, max(max(imp["height"].values()), max(imp["period"].values())) * 1.25)
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), dpi=150, sharey=True)
    for ax, target, title in ((axes[0], "height", "Wave height"), (axes[1], "period", "Wave period")):
        vals = [max(imp[target][g], 0) for g in groups]
        bars = ax.barh([labels[g] for g in groups], vals, color=BLUE, height=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_width() + top * 0.01, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                    va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0, top)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Drop in R² when this input is scrambled")
    fig.suptitle(f"How much each input matters to the predictions ({name})", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "input_importance.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--location", action="append", default=[], help="location key (repeatable)")
    ap.add_argument("--all", action="store_true", help="every location")
    ap.add_argument("--no-refit", action="store_true", help="ship the held-out models (skip the all-data refit)")
    args = ap.parse_args()
    keys = list(LOCATIONS) if args.all else args.location
    if not keys:
        ap.error("give --location KEY (repeatable) or --all. Keys: " + ", ".join(LOCATIONS))
    for key in keys:
        train_location(key, refit=not args.no_refit)


if __name__ == "__main__":
    main()
