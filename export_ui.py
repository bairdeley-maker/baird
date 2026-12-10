"""Export the trained models so the web interface (ui/index.html) can run them in the browser.

Each scikit-learn gradient-boosted model is a sum of small decision trees. This writes
every tree's nodes into one compact binary blob per location (stored as base64 text in
ui/models/<location>.model.txt), plus a JSON file with the
location's settings, defaults, accuracy and the layout of the binary file.

Run:  python export_ui.py            (after train.py)
Then: python -m http.server 8000 -d ui    and open http://localhost:8000

Blob layout before base64 (little-endian), N = total nodes, T = total trees:
  float64[N]  threshold for split nodes, value for leaves
  uint8[N]    feature index (255 = leaf)
  uint8[N]    1 if a missing value goes left
  uint8[N]    left child (index within its tree)
  uint8[N]    right child (index within its tree)
  uint8[T]    node count of each tree (trees in model order, see JSON "models")
"""
from __future__ import annotations

import base64
import json

import joblib
import numpy as np

from common import ROOT, model_path
from locations import LOCATIONS

UI_DIR = ROOT / "ui"
LEAF = 255


def export_location(key: str) -> None:
    bundle = joblib.load(model_path(key))
    loc = LOCATIONS[key]
    thr, feat, miss, left, right, counts, models = [], [], [], [], [], [], []
    order = ([("height", "mean")] + [("height", q) for q in bundle["range_quantiles"]]
             + [("period", "mean")] + [("period", q) for q in bundle["range_quantiles"]]
             + [("log_steepness", q) for q in bundle["steep_quantiles"]])
    for target, q in order:
        est = bundle["models"][target][q]
        assert est.n_trees_per_iteration_ == 1
        base = float(np.ravel(est._baseline_prediction)[0])
        n_trees = 0
        for it in est._predictors:
            nodes = it[0].nodes
            if len(nodes) > 255:
                raise ValueError("tree too large for the uint8 layout")
            is_leaf = nodes["is_leaf"].astype(bool)
            if nodes["is_categorical"].any():
                raise ValueError("categorical splits are not supported")
            thr.append(np.where(is_leaf, nodes["value"], nodes["num_threshold"]).astype("<f8"))
            feat.append(np.where(is_leaf, LEAF, nodes["feature_idx"]).astype(np.uint8))
            miss.append(nodes["missing_go_to_left"].astype(np.uint8))
            left.append(np.where(is_leaf, 0, nodes["left"]).astype(np.uint8))
            right.append(np.where(is_leaf, 0, nodes["right"]).astype(np.uint8))
            counts.append(len(nodes))
            n_trees += 1
        models.append({"target": target, "q": q if q == "mean" else float(q), "base": base, "trees": n_trees})

    UI_DIR.joinpath("models").mkdir(parents=True, exist_ok=True)
    blob = b"".join([np.concatenate(thr).tobytes(), np.concatenate(feat).tobytes(), np.concatenate(miss).tobytes(),
                     np.concatenate(left).tobytes(), np.concatenate(right).tobytes(),
                     np.array(counts, dtype=np.uint8).tobytes()])
    # stored as base64 text so it can be served anywhere that serves .txt
    for old in UI_DIR.joinpath("models").glob(f"{key}.bin"):
        old.unlink()
    (UI_DIR / "models" / f"{key}.model.txt").write_text(base64.b64encode(blob).decode("ascii"))
    m = bundle["metrics"]
    meta = {
        "key": key, "name": loc.name, "spots": loc.spots, "buoy": loc.buoy, "buoy_desc": loc.buoy_desc,
        "tide_station": loc.tide_station, "tide_desc": loc.tide_desc, "facing": loc.facing, "slope": loc.slope,
        "features": bundle["features"], "range_quantiles": list(bundle["range_quantiles"]),
        "steep_quantiles": bundle["steep_quantiles"], "defaults": bundle["defaults"],
        "nodes": int(sum(counts)), "trees": len(counts), "bytes": len(blob), "models": models,
        "accuracy": {"test_year": m["test_year"], "height_mae": m["height"]["mae"],
                     "height_baseline_mae": m["height"]["baseline_mae_always_average"],
                     "height_r2": m["height"]["r2"], "range_coverage": m["height"]["range_90pct_coverage"],
                     "period_mae": m["period"]["mae"], "plunging_auc": m["shape"].get("plunging_auc"),
                     "years": m["years_used"], "n_years": m["n_years"],
                     "big_wave_cutoff": m["height"]["big_wave_threshold_m"],
                     "big_actual": m["height"]["big_waves_avg_actual_m"],
                     "big_predicted": m["height"]["big_waves_avg_predicted_m"]},
    }
    (UI_DIR / "models" / f"{key}.json").write_text(json.dumps(meta))
    print(f"{key}: {len(counts):,} trees, {sum(counts):,} nodes, {len(blob) / 1e6:.1f} MB")


def main() -> None:
    done = []
    for key in LOCATIONS:
        if model_path(key).exists():
            export_location(key)
            done.append(key)
    (UI_DIR / "models" / "index.json").write_text(json.dumps(done))
    print("exported:", ", ".join(done))


if __name__ == "__main__":
    main()
