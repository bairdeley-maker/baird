"""Predict wave size and shape from wind, tide and water temperature for a surf region.

Examples
  python predict.py --location los-angeles --wind-speed 15 --wind-dir NW --tide 4 --water-temp 64 --units us
  python predict.py --location san-diego --wind-speed 3 --wind-dir 90 --tide 0.4 --water-temp 17
  python predict.py --location orange-county --wind-speed 8 --wind-dir W --tide 1 --water-temp 18 --beach-slope 0.06
  python predict.py --list-locations

Height is significant wave height (average of the biggest third of waves) out at the
buoy, before the waves reach the beach.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from common import SHAPE_DESCRIPTIONS, SHAPES, build_features, model_path, surface_condition, swell_type
from locations import DEFAULT_LOCATION, LOCATIONS, get_location
from train import shape_probabilities

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
M_PER_FT, MS_PER_MPH = 0.3048, 0.44704
HISTORY_HOURS = 800    # enough for the longest feature window (30 days)


def parse_direction(text: str) -> float:
    t = text.strip().upper()
    if t in COMPASS:
        return COMPASS.index(t) * 22.5
    try:
        return float(t) % 360
    except ValueError:
        raise SystemExit(f"Direction '{text}' not recognised. Use degrees (0-360) or a compass point like NW.")


def compass(deg: float) -> str:
    return COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def feature_row(wind_ms, wind_dir, gust_ms, wind24_ms, wind24_dir, tide_m, tide_rate,
                tide_range, wtmp_c, wtmp_change, facing) -> pd.DataFrame:
    """Build the same features training used, assuming steady conditions beforehand.

    The last 6 hours are the current wind; before that the wind is the past-day average.
    Water temperature held its current value for the last 48 hours and was `wtmp_change`
    warmer/cooler before that.
    """
    n = HISTORY_HOURS
    hours = pd.date_range("2000-01-01", periods=n, freq="h", tz="UTC")
    idx = np.arange(n)
    recent = idx >= n - 6
    hourly = pd.DataFrame(index=hours)
    hourly["wspd"] = np.where(recent, wind_ms, wind24_ms)
    hourly["wdir"] = np.where(recent, wind_dir, wind24_dir)
    hourly["gst"] = np.where(recent, gust_ms, wind24_ms * gust_ms / max(wind_ms, 0.1))
    hourly["tide_m"] = tide_m
    hourly["wtmp"] = np.where(idx >= n - 48, wtmp_c, wtmp_c - wtmp_change)
    row = build_features(hourly, facing).iloc[[-1]].copy()
    row["tide_rate"] = tide_rate
    row["tide_range"] = tide_range
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--location", default=DEFAULT_LOCATION, help="surf region (see --list-locations)")
    ap.add_argument("--list-locations", action="store_true", help="show the available regions and exit")
    ap.add_argument("--wind-speed", type=float, help="current wind speed")
    ap.add_argument("--wind-dir", help="direction the wind comes FROM: degrees or N/NW/WSW...")
    ap.add_argument("--tide", type=float, help="tide height above mean lower low water")
    ap.add_argument("--water-temp", type=float, help="sea surface temperature")
    ap.add_argument("--units", choices=["metric", "us"], default="metric",
                    help="metric: m/s, m, °C (default).  us: mph, ft, °F")
    ap.add_argument("--gust", type=float, help="gust speed (default: typical gust for that wind)")
    ap.add_argument("--wind-speed-24h", type=float, help="average wind over the past day (default: same as now)")
    ap.add_argument("--wind-dir-24h", help="average wind direction over the past day (default: same as now)")
    ap.add_argument("--tide-trend", choices=["rising", "falling", "slack"], default="slack")
    ap.add_argument("--water-temp-change", type=float, default=0.0,
                    help="change in water temp over the past 2 days, e.g. -1.5 after upwelling")
    ap.add_argument("--beach-slope", type=float,
                    help="slope of the beach/reef the waves break on (default: the region's typical 0.03; "
                         "flat sand ~0.02, typical beach 0.03, steep beach or reef 0.05-0.1)")
    ap.add_argument("--beach-facing", help="direction your beach faces out to sea (default: the region's)")
    args = ap.parse_args()

    if args.list_locations:
        for loc in LOCATIONS.values():
            print(f"  {loc.key:17s} {loc.name}: {loc.spots}  [buoy {loc.buoy}, tide {loc.tide_desc}]")
        return
    for flag in ("wind_speed", "wind_dir", "tide", "water_temp"):
        if getattr(args, flag) is None:
            ap.error(f"--{flag.replace('_', '-')} is required")

    loc = get_location(args.location)
    if not model_path(loc.key).exists():
        raise SystemExit(f"No trained model for '{loc.key}'. Run: python train.py --location {loc.key}")
    bundle = joblib.load(model_path(loc.key))
    models, d = bundle["models"], bundle["defaults"]
    slope = args.beach_slope if args.beach_slope is not None else loc.slope
    facing = parse_direction(args.beach_facing) if args.beach_facing else float(loc.facing)

    us = args.units == "us"
    to_ms = (lambda v: v * MS_PER_MPH) if us else (lambda v: v)
    wind = to_ms(args.wind_speed)
    wdir = parse_direction(args.wind_dir)
    gust = to_ms(args.gust) if args.gust is not None else wind * d["gust_ratio_median"]
    wind24 = to_ms(args.wind_speed_24h) if args.wind_speed_24h is not None else wind
    wdir24 = parse_direction(args.wind_dir_24h) if args.wind_dir_24h else wdir
    tide_m = args.tide * M_PER_FT if us else args.tide
    wtmp = (args.water_temp - 32) * 5 / 9 if us else args.water_temp
    wtmp_change = args.water_temp_change * 5 / 9 if us else args.water_temp_change
    rate = {"rising": 1, "falling": -1, "slack": 0}[args.tide_trend] * d["tide_rate_abs_median"]

    X = feature_row(wind, wdir, gust, wind24, wdir24, tide_m, rate, d["tide_range_median"], wtmp, wtmp_change, facing)

    h = models["height"]["mean"].predict(X)[0]
    h_lo, h_hi = (models["height"][q].predict(X)[0] for q in bundle["range_quantiles"])
    t = models["period"]["mean"].predict(X)[0]
    t_lo, t_hi = (models["period"][q].predict(X)[0] for q in bundle["range_quantiles"])
    steep_q = np.sort([models["log_steepness"][q].predict(X)[0] for q in bundle["steep_quantiles"]])
    probs = shape_probabilities(steep_q[None, :], slope)[0]
    h_lo, h_hi = min(h_lo, h), max(h_hi, h)
    t_lo, t_hi = min(t_lo, t), max(t_hi, t)

    ft = lambda m: m / M_PER_FT
    wind_txt = f"{args.wind_speed:g} {'mph' if us else 'm/s'} from {compass(wdir)} ({wdir:.0f}°)"
    tide_txt = f"{args.tide:g} {'ft' if us else 'm'} ({args.tide_trend})"
    temp_txt = f"{args.water_temp:g} {'°F' if us else '°C'}"
    print(f"\n{loc.name}  (buoy {loc.buoy}; {loc.spots})")
    print(f"Conditions: wind {wind_txt}, tide {tide_txt}, water {temp_txt}")
    print(f"Beach: slope {slope}, facing {compass(facing)}\n")
    print(f"  Wave height   {ft(h):4.1f} ft ({h:.1f} m)    90% range {ft(h_lo):.1f}–{ft(h_hi):.1f} ft "
          f"({h_lo:.1f}–{h_hi:.1f} m)")
    print(f"  Wave period   {t:4.1f} s              90% range {t_lo:.0f}–{t_hi:.0f} s  -> {swell_type(t)}")
    order = np.argsort(-probs)
    best = SHAPES[order[0]]
    pct = lambda p: "<2%" if p < 0.02 else f"{p:.0%}"
    print(f"  Wave shape    {best.upper()}   (" +
          ", ".join(f"{SHAPES[i]} {pct(probs[i])}" for i in order) + ")")
    print(f"                {SHAPE_DESCRIPTIONS[best]}")
    print(f"  Wave surface  {surface_condition(wind, wdir, facing)}")
    tr = d["train_range"]
    checks = [(wind, tr["wind_ms"], "wind speed", "m/s"),
              (tide_m, tr["tide_m"], "tide", "m"),
              (wtmp, tr["wtmp_c"], "water temperature", "°C")]
    for value, (lo_t, hi_t), label, unit in checks:
        if not lo_t <= value <= hi_t:
            print(f"\n  WARNING: {label} {value:.1f} {unit} is outside the range seen in training "
                  f"({lo_t:.1f}–{hi_t:.1f} {unit}). The prediction is an extrapolation and less reliable.")
    m = bundle["metrics"]
    print(f"\n  Note: typical height error on unseen data is about {m['height']['mae']:.2f} m "
          f"({ft(m['height']['mae']):.1f} ft). Period is much less certain: swell is made by distant storms "
          f"that local wind can't see.")


if __name__ == "__main__":
    main()
