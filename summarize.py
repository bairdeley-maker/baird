"""Collect every location's held-out results into one table and chart.

Run:  python summarize.py
Writes: reports/summary.md, reports/summary.png
"""
from __future__ import annotations

import json

from common import ROOT, report_dir
from locations import LOCATIONS


def main() -> None:
    rows = []
    for key, loc in LOCATIONS.items():
        path = report_dir(key) / "metrics.json"
        if path.exists():
            rows.append((loc, json.loads(path.read_text())))
    if not rows:
        raise SystemExit("No metrics yet. Run python train.py --all first.")

    lines = ["# Results by region",
             "",
             "Every score is from a full year the model never saw in training (the most recent year with "
             "nearly complete data). The shipped models were then refit on all available hours.",
             "",
             "| Region | Buoy | Years of data | Test year | Height error (m) | vs. guessing average | R² | "
             "90% range holds | Period error (s) | vs. average | Plunging AUC |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for loc, m in rows:
        h, p, s = m["height"], m["period"], m["shape"]
        lines.append(
            f"| {loc.name} | {loc.buoy} | {m['n_years']} ({m['years_used'][0]}–{m['years_used'][1]}) | {m['test_year']} | "
            f"{h['mae']:.2f} | {h['baseline_mae_always_average']:.2f} | {h['r2']:.2f} | {h['range_90pct_coverage']:.0%} | "
            f"{p['mae']:.1f} | {p['baseline_mae_always_average']:.1f} | {s.get('plunging_auc', float('nan')):.2f} |")
    lines += ["", "## Biggest waves", "",
              "Averaging models smooth out extremes. For the largest 5% of waves in each test year:", "",
              "| Region | Big-wave cutoff (m) | Measured average (m) | Predicted average (m) |", "|---|---|---|---|"]
    for loc, m in rows:
        h = m["height"]
        lines.append(f"| {loc.name} | ≥ {h['big_wave_threshold_m']} | {h['big_waves_avg_actual_m']} | "
                     f"{h['big_waves_avg_predicted_m']} |")
    lines += ["", "## What drives the predictions", "",
              "Drop in R² (wave height) when each input group is scrambled. Bigger = the model leans on it more.",
              "", "| Region | Wind | Tide | Water temperature |", "|---|---|---|---|"]
    for loc, m in rows:
        i = m["importance_r2_drop"]["height"]
        lines.append(f"| {loc.name} | {i['wind']:.2f} | {i['tide']:.3f} | {i['water_temp']:.3f} |")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
    names = [loc.name for loc, _ in rows]
    model = [m["height"]["mae"] for _, m in rows]
    base = [m["height"]["baseline_mae_always_average"] for _, m in rows]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.6), dpi=150)
    ys = range(len(rows))
    ax.barh([y + 0.2 for y in ys], base, height=0.36, color=ORANGE, label="Guessing the average")
    ax.barh([y - 0.2 for y in ys], model, height=0.36, color=BLUE, label="Wave model")
    for y, b, v in zip(ys, base, model):
        ax.text(b + 0.01, y + 0.2, f"{b:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.text(v + 0.01, y - 0.2, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys), names)
    ax.invert_yaxis()
    ax.set_xlabel("Typical wave-height error on a held-out year (m, lower is better)")
    ax.set_title("Wave-height error by region", loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(base) * 1.15)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "summary.png")


if __name__ == "__main__":
    main()
