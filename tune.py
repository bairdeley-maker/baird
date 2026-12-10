"""Pick model settings and the best input features, using cross-validation by whole years.

Why by whole years: neighbouring hours are near-duplicates, so a random split would
leak and flatter every setting. Here each fold holds out entire years the model never
trained on. Each location's final test year is excluded from tuning altogether, so the
reported test scores stay honest.

Run:  python tune.py features     # compare feature sets
      python tune.py params       # random search of model settings
Writes reports/tuning_*.json and (for params) tuned_params.json.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import common
from common import FEATURE_GROUPS, build_features, choose_test_year, dataset_path, deep_water_wavelength
from locations import get_location

TUNE_LOCATIONS = ["san-francisco", "los-angeles", "orange-county"]   # three different buoys/climates
STRIDE = 6          # use every 6th hour while tuning; hours are highly repeated information
FOLDS = 4
TARGETS = ("height", "period", "log_steepness")

BASE_FEATURES = (["wspd", "gst", "wind_e", "wind_n", "onshore", "alongshore"]
                 + [f"{n}_{w}h" for w in (6, 24, 48) for n in ("wspd_mean", "wind_e_mean", "wind_n_mean")]
                 + ["wspd_max_24h", "tide_m", "tide_rate", "tide_range", "wtmp", "wtmp_change_48h"])
WIND_EXTRA = [f for f in FEATURE_GROUPS["wind"] if f not in BASE_FEATURES]
TEMP_EXTRA = [f for f in FEATURE_GROUPS["water_temp"] if f not in BASE_FEATURES]
FEATURE_SETS = {
    "base (original)": BASE_FEATURES,
    "base + longer/steadier wind": BASE_FEATURES + WIND_EXTRA,
    "base + water-temp trends": BASE_FEATURES + TEMP_EXTRA,
    "all (wind + temp extras)": common.FEATURES,
}
DEFAULT_PARAMS = dict(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200,
                      l2_regularization=1.0)


def load_pool():
    pool = {}
    for key in TUNE_LOCATIONS:
        loc = get_location(key)
        d = pd.read_csv(dataset_path(key), index_col=0, parse_dates=True)
        X = build_features(d, loc.facing)
        y = pd.DataFrame({"height": d["wvht"], "period": d["dpd"],
                          "log_steepness": np.log(d["wvht"] / deep_water_wavelength(d["dpd"]))})
        usable = np.isfinite(y).all(axis=1) & (y["height"] > 0.05) & X[["wspd", "wtmp"]].notna().all(axis=1)
        keep = usable & (d.index.year != choose_test_year(d))
        idx = np.flatnonzero(keep.to_numpy())[::STRIDE]
        pool[key] = (X.iloc[idx], y.iloc[idx], d.index.year.to_numpy()[idx])
        print(f"  {key}: {len(idx):,} tuning rows from {len(set(pool[key][2]))} years", flush=True)
    return pool


def evaluate(params, cols, pool, seed=0):
    """Mean over locations and folds of (model error / error of guessing the average)."""
    ratios = {t: [] for t in TARGETS}
    for key, (X, y, years) in pool.items():
        for tr, va in GroupKFold(n_splits=FOLDS).split(X, groups=years):
            for t in TARGETS:
                m = HistGradientBoostingRegressor(random_state=seed, **params).fit(X.iloc[tr][cols], y[t].iloc[tr])
                err = np.abs(y[t].iloc[va] - m.predict(X.iloc[va][cols])).mean()
                base = np.abs(y[t].iloc[va] - y[t].iloc[tr].mean()).mean()
                ratios[t].append(err / base)
    out = {t: float(np.mean(v)) for t, v in ratios.items()}
    out["score"] = float(np.mean(list(out.values())))     # lower is better
    return out


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "features"
    common.REPORT_ROOT = common.ROOT / "reports"
    print("Loading data...", flush=True)
    pool = load_pool()
    out_dir = common.ROOT / "reports"
    out_dir.mkdir(exist_ok=True)

    if mode == "features":
        results = {}
        for name, cols in FEATURE_SETS.items():
            t0 = time.time()
            results[name] = {"n_features": len(cols), **evaluate(DEFAULT_PARAMS, cols, pool)}
            r = results[name]
            print(f"{name:32s} n={len(cols):2d}  height {r['height']:.4f}  period {r['period']:.4f}  "
                  f"steepness {r['log_steepness']:.4f}  score {r['score']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        (out_dir / "tuning_features.json").write_text(json.dumps(results, indent=2))

    elif mode == "params":
        rng = np.random.default_rng(42)
        space = dict(learning_rate=[0.02, 0.03, 0.05, 0.08], max_iter=[300, 500, 800],
                     max_leaf_nodes=[7, 15, 31, 63], min_samples_leaf=[50, 100, 200, 400, 800],
                     l2_regularization=[0.0, 1.0, 5.0, 20.0], max_features=[0.5, 0.8, 1.0])
        n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 14
        trials = [dict(DEFAULT_PARAMS, max_features=1.0)]
        for _ in range(n_trials):
            trials.append({k: (v[rng.integers(len(v))]).item() for k, v in
                           ((k, np.array(v)) for k, v in space.items())})
        cols = common.FEATURES
        results = []
        for i, p in enumerate(trials):
            t0 = time.time()
            r = evaluate(p, cols, pool)
            results.append({"params": p, **r})
            tag = "default" if i == 0 else f"trial {i}"
            print(f"{tag:9s} score {r['score']:.4f}  (h {r['height']:.4f} p {r['period']:.4f} s {r['log_steepness']:.4f})  "
                  f"{p}  ({time.time()-t0:.0f}s)", flush=True)
            (out_dir / "tuning_params.json").write_text(json.dumps(results, indent=2))
        best = min(results, key=lambda r: r["score"])
        print("\nBEST:", best["score"], best["params"], "| default:", results[0]["score"])
        (common.ROOT / "tuned_params.json").write_text(json.dumps(best["params"], indent=2))


if __name__ == "__main__":
    main()
