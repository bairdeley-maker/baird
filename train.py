"""Train the wave model and measure how good it is on a year it never saw.

Run:  python train.py          (after fetch_data.py)
Saves: models/wave_model.joblib, reports/metrics.json, reports/*.png
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from common import (BEACH_SLOPE, BUOY_ID, BUOY_NAME, DATASET_PATH, FEATURE_GROUPS, FEATURES,
                    MODEL_PATH, REPORT_DIR, SHAPES, TEST_YEAR, TIDE_STATION, build_features,
                    deep_water_wavelength, iribarren, shape_from_iribarren)

RANGE_Q = (0.05, 0.95)  # "likely range" = middle 90% of outcomes
STEEP_Q = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
GB = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200,
          l2_regularization=1.0, random_state=0)


def fit(X, y, quantile=None):
    params = dict(GB)
    if quantile is not None:
        params.update(loss="quantile", quantile=quantile, max_iter=400, learning_rate=0.05)
    return HistGradientBoostingRegressor(**params).fit(X, y)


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
    p_surging = below_surge
    p_plunging = below_plunge - below_surge
    p_spilling = 1 - below_plunge
    return np.column_stack([p_spilling, p_plunging, p_surging])


def grouped_importance(models, X, y, metric, rng):
    """How much worse the model gets when one input group is scrambled."""
    base = metric(y, models.predict(X))
    out = {}
    for group, cols in FEATURE_GROUPS.items():
        drops = []
        for _ in range(3):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[perm]
            drops.append(base - metric(y, models.predict(Xp)))
        out[group] = float(np.mean(drops))
    return out


def main() -> None:
    t0 = time.time()
    data = pd.read_csv(DATASET_PATH, index_col=0, parse_dates=True)
    X = build_features(data)
    height = data["wvht"]
    period = data["dpd"]
    log_steep = np.log(height / deep_water_wavelength(period))

    usable = height.notna() & period.notna() & X[["wspd", "wtmp"]].notna().all(axis=1)
    train = usable & (data.index.year != TEST_YEAR)
    test = usable & (data.index.year == TEST_YEAR)
    Xtr, Xte = X[train], X[test]
    print(f"Training hours: {train.sum():,} (all usable years except {TEST_YEAR})"
          f"   Test hours: {test.sum():,} ({TEST_YEAR}, never seen in training)")

    models = {"height": {}, "period": {}, "log_steepness": {}}
    for name, y in (("height", height), ("period", period)):
        models[name]["mean"] = fit(Xtr, y[train])
        for q in RANGE_Q:
            models[name][q] = fit(Xtr, y[train], quantile=q)
        print(f"  trained {name} models")
    for q in STEEP_Q:
        models["log_steepness"][q] = fit(Xtr, log_steep[train], quantile=q)
    print("  trained steepness (shape) models")

    # ---------------- evaluation on the held-out year ----------------
    metrics = {"buoy": BUOY_NAME, "tide_station": TIDE_STATION, "test_year": TEST_YEAR,
               "train_hours": int(train.sum()), "test_hours": int(test.sum())}
    preds = {}
    for name, y in (("height", height), ("period", period)):
        yt = y[test].values
        p = models[name]["mean"].predict(Xte)
        lo, hi = (models[name][q].predict(Xte) for q in RANGE_Q)
        baseline = np.full_like(yt, y[train].mean())
        preds[name] = (p, lo, hi)
        metrics[name] = {
            "mae": round(float(mean_absolute_error(yt, p)), 3),
            "baseline_mae_always_average": round(float(mean_absolute_error(yt, baseline)), 3),
            "r2": round(float(r2_score(yt, p)), 3),
            "range_90pct_coverage": round(float(np.mean((yt >= lo) & (yt <= hi))), 3),
        }

    steep_q = np.sort(np.column_stack([models["log_steepness"][q].predict(Xte) for q in STEEP_Q]), axis=1)
    probs = shape_probabilities(steep_q, BEACH_SLOPE)
    predicted_shape = np.array(SHAPES)[probs.argmax(axis=1)]
    actual_shape = shape_from_iribarren(iribarren(height[test], period[test], BEACH_SLOPE)).astype(str)
    is_plunging = (actual_shape == "plunging").astype(int)
    train_rate = float(np.mean(shape_from_iribarren(iribarren(height[train], period[train], BEACH_SLOPE)) == "plunging"))
    metrics["shape"] = {
        "beach_slope": BEACH_SLOPE,
        "actual_share": {s: round(float(np.mean(actual_shape == s)), 3) for s in SHAPES},
        "plunging_auc": round(float(roc_auc_score(is_plunging, probs[:, 1])), 3),
        "plunging_hit_rate_top10pct": round(float(is_plunging[probs[:, 1] >= np.quantile(probs[:, 1], 0.9)].mean()), 3),
        "plunging_hit_rate_overall": round(float(is_plunging.mean()), 3),
        "plunging_brier": round(float(np.mean((probs[:, 1] - is_plunging) ** 2)), 4),
        "plunging_brier_baseline": round(float(np.mean((train_rate - is_plunging) ** 2)), 4),
        "avg_predicted_plunging_prob_when_actually_plunging": round(float(probs[is_plunging == 1, 1].mean()), 3),
        "avg_predicted_plunging_prob_when_actually_spilling": round(float(probs[is_plunging == 0, 1].mean()), 3),
    }

    rng = np.random.default_rng(0)
    metrics["importance_r2_drop"] = {
        "height": grouped_importance(models["height"]["mean"], Xte, height[test].values, r2_score, rng),
        "period": grouped_importance(models["period"]["mean"], Xte, period[test].values, r2_score, rng),
    }

    # values the prediction tool uses when you leave optional inputs out
    defaults = {
        "tide_rate_abs_median": float(X.loc[train, "tide_rate"].abs().median()),
        "tide_range_median": float(X.loc[train, "tide_range"].median()),
        "gust_ratio_median": float((data.loc[train, "gst"] / data.loc[train, "wspd"]).replace(np.inf, np.nan)
                                   [data.loc[train, "wspd"] > 3].median()),
        # the range of conditions the model was trained on; predict.py warns outside it
        "train_range": {
            "wind_ms": [float(data.loc[train, "wspd"].min()), float(data.loc[train, "wspd"].max())],
            "tide_m": [float(data.loc[train, "tide_m"].min()), float(data.loc[train, "tide_m"].max())],
            "wtmp_c": [float(data.loc[train, "wtmp"].min()), float(data.loc[train, "wtmp"].max())],
        },
    }

    bundle = {"models": models, "features": FEATURES, "steep_quantiles": STEEP_Q, "range_quantiles": RANGE_Q,
              "defaults": defaults, "metrics": metrics, "buoy": BUOY_ID, "tide_station": TIDE_STATION}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    make_charts(data.index[test], height[test].values, preds["height"], metrics)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {MODEL_PATH} ({time.time() - t0:.0f}s)")


def make_charts(times, actual, height_pred, metrics) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    BLUE, ORANGE = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

    # 1) A winter stretch of the test year: measured vs predicted wave height
    p, lo, hi = height_pred
    frame = pd.DataFrame({"actual": actual, "pred": p, "lo": lo, "hi": hi}, index=times)
    window = frame.loc[f"{TEST_YEAR}-01":f"{TEST_YEAR}-02"].asfreq("h")
    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    ax.fill_between(window.index, window["lo"], window["hi"], color=ORANGE, alpha=0.18, linewidth=0,
                    label="Predicted likely range (90% of outcomes)")
    ax.plot(window.index, window["actual"], color=BLUE, linewidth=1.6, label="Measured by buoy")
    ax.plot(window.index, window["pred"], color=ORANGE, linewidth=1.6, label="Predicted from wind, tide, water temp")
    last = window.dropna().index[-1]
    ax.annotate("Measured", (last, window.loc[last, "actual"]), xytext=(6, 0), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.annotate("Predicted", (last, window.loc[last, "pred"]), xytext=(6, -10), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.set_title(f"Wave height, Jan–Feb {TEST_YEAR}: measured vs predicted ({BUOY_NAME})",
                 loc="left", fontsize=11, color=INK)
    ax.set_ylabel("Significant wave height (m)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2)
    h = metrics["height"]
    fig.text(0.01, 0.01, f"Held-out year (not used in training). Typical error {h['mae']:.2f} m vs "
             f"{h['baseline_mae_always_average']:.2f} m for always guessing the average. "
             f"Gaps = buoy outages.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(REPORT_DIR / "height_measured_vs_predicted.png")
    plt.close(fig)

    # 2) What the model leans on, by input group
    imp = metrics["importance_r2_drop"]
    labels = {"wind": "Wind", "tide": "Tide", "water_temp": "Water temperature"}
    groups = list(labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), dpi=150, sharey=True)
    for ax, target, title in ((axes[0], "height", "Wave height"), (axes[1], "period", "Wave period")):
        vals = [max(imp[target][g], 0) for g in groups]
        bars = ax.barh([labels[g] for g in groups], vals, color=BLUE, height=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_width() + 0.005, b.get_y() + b.get_height() / 2, f"{v:.2f}",
                    va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0, max(0.05, max(max(imp["height"].values()), max(imp["period"].values())) * 1.25))
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Drop in R² when this input is scrambled")
    fig.suptitle("How much each input matters to the predictions", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "input_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
