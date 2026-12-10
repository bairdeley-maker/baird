"""Check that the browser engine (ui/engine.js) gives the same answers as Python.

Runs a few hundred random and edge-case inputs through both and compares every output.
Needs Node.js. Run after export_ui.py:  python test_engine.py
"""
from __future__ import annotations

import json
import subprocess
import sys

import joblib
import numpy as np

from common import ROOT, model_path
from locations import LOCATIONS
from predict import feature_row
from train import shape_probabilities

NODE = r"""
const fs = require('fs'), E = require(process.argv[1]);
const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = {};
for (const [key, list] of Object.entries(cases)) {
  const meta = JSON.parse(fs.readFileSync(process.argv[2] + '/' + key + '.json'));
  const b = Buffer.from(fs.readFileSync(process.argv[2] + '/' + key + '.model.txt', 'utf8'), 'base64');
  const eng = E.load(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
  out[key] = list.map(c => { const r = E.predict(eng, c); return [r.h, r.hLo, r.hHi, r.t, r.tLo, r.tHi, ...r.probs]; });
}
process.stdout.write(JSON.stringify(out));
"""


def python_predict(bundle, c):
    d = bundle["defaults"]
    gust = c["wind"] * d["gust_ratio_median"]
    X = feature_row(c["wind"], c["dir"], gust, c["wind24"], c["dir24"], c["tide"],
                    c["trend"] * d["tide_rate_abs_median"], d["tide_range_median"], c["wtmp"], c["wtmpChange"],
                    c["facing"])
    m = bundle["models"]
    h, t = m["height"]["mean"].predict(X)[0], m["period"]["mean"].predict(X)[0]
    lo, hi = bundle["range_quantiles"]
    hl, hh = min(m["height"][lo].predict(X)[0], h), max(m["height"][hi].predict(X)[0], h)
    tl, th = min(m["period"][lo].predict(X)[0], t), max(m["period"][hi].predict(X)[0], t)
    sq = np.sort([m["log_steepness"][q].predict(X)[0] for q in bundle["steep_quantiles"]])
    return [h, hl, hh, t, tl, th, *shape_probabilities(sq[None, :], c["slope"])[0]]


def main() -> None:
    rng = np.random.default_rng(1)
    cases, expected = {}, {}
    keys = [k for k in LOCATIONS if (ROOT / "ui" / "models" / f"{k}.model.txt").exists()]
    for key in keys:
        bundle = joblib.load(model_path(key))
        lst = []
        for i in range(60):
            c = {"wind": float(rng.uniform(0, 22)), "dir": float(rng.uniform(0, 360)),
                 "wind24": float(rng.uniform(0, 22)), "dir24": float(rng.uniform(0, 360)),
                 "tide": float(rng.uniform(-0.6, 2.3)), "trend": int(rng.integers(-1, 2)),
                 "wtmp": float(rng.uniform(8, 24)), "wtmpChange": float(rng.uniform(-3, 3)),
                 "slope": float(rng.choice([0.02, 0.03, 0.05, 0.08])), "facing": float(bundle["facing"])}
            if i == 0:
                c.update(wind=0.0, wind24=0.0)                       # dead calm
            if i == 1:
                c.update(wind=30.0, wind24=28.0, wtmp=30.0)           # outside training range
            lst.append(c)
        cases[key] = lst
        expected[key] = [python_predict(bundle, c) for c in lst]
    res = subprocess.run(["node", "-e", NODE, str(ROOT / "ui" / "engine.js"), str(ROOT / "ui" / "models")],
                         input=json.dumps(cases), capture_output=True, text=True, check=True)
    got = json.loads(res.stdout)
    worst = 0.0
    for key in keys:
        diff = np.abs(np.array(got[key]) - np.array(expected[key])).max()
        worst = max(worst, diff)
        print(f"{key}: {len(cases[key])} cases, largest difference {diff:.2e}")
    print("PASS" if worst < 1e-6 else "FAIL", f"(worst {worst:.2e})")
    sys.exit(0 if worst < 1e-6 else 1)


if __name__ == "__main__":
    main()
