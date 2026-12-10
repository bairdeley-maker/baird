"""Download real ocean measurements from NOAA and build one hourly table per location.

Sources
- NOAA National Data Buoy Center (NDBC), historical standard meteorological data:
  wind speed, gusts, wind direction, wave height, wave period, water temperature.
  Every year NOAA has published for the buoy is used (back to the 1980s/1990s).
- NOAA CO-OPS tide predictions for a nearby tide station (hourly, metres above MLLW).

Run:  python fetch_data.py --all
      python fetch_data.py --location los-angeles --location san-diego
Output: data/<location>/hourly_dataset.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import RAW_DIR, dataset_path
from locations import FIRST_YEAR, LAST_YEAR, LOCATIONS, get_location
from ndbc_parse import parse_stdmet

NDBC_URL = "https://www.ndbc.noaa.gov/data/historical/stdmet/{buoy}h{year}.txt.gz"
TIDE_URL = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=predictions"
            "&station={station}&begin_date={year}0101&end_date={year}1231&datum=MLLW"
            "&units=metric&time_zone=gmt&interval=h&format=json&application=wave_model")


def download(url: str, dest) -> bytes | None:
    """Fetch a URL once and cache it. Returns None if NOAA has no such file (HTTP 404)."""
    if dest.exists():
        return dest.read_bytes()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                data = r.read()
            dest.write_bytes(data)
            return data
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            err = exc
        except Exception as exc:  # network hiccup: back off and retry
            err = exc
        if attempt == 4:
            raise err
        print(f"  retrying {url} ({err})", file=sys.stderr)
        time.sleep(2 ** attempt)


def buoy_year(buoy: str, year: int) -> pd.DataFrame | None:
    raw = download(NDBC_URL.format(buoy=buoy, year=year), RAW_DIR / f"{buoy}h{year}.txt.gz")
    return None if raw is None else parse_stdmet(raw)


def tide_year(station: str, year: int) -> pd.Series | None:
    raw = download(TIDE_URL.format(station=station, year=year), RAW_DIR / f"tide_{station}_{year}.json")
    if raw is None:
        return None
    preds = json.loads(raw).get("predictions")
    if not preds:
        return None
    return pd.Series([float(p["v"]) for p in preds],
                     index=pd.to_datetime([p["t"] for p in preds], utc=True), name="tide_m")


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Average readings into hourly values (wind direction as a vector average)."""
    df = df.copy()
    rad = np.deg2rad(df["WDIR"])
    df["_s"], df["_c"] = np.sin(rad), np.cos(rad)
    agg = df.groupby(df.index.floor("h")).agg(
        wspd=("WSPD", "mean"), gst=("GST", "mean"), _s=("_s", "mean"), _c=("_c", "mean"),
        wvht=("WVHT", "mean"), dpd=("DPD", "mean"), apd=("APD", "mean"), wtmp=("WTMP", "mean"),
    )
    agg["wdir"] = (np.rad2deg(np.arctan2(agg["_s"], agg["_c"])) + 360) % 360
    agg.index.name = "time"
    return agg.drop(columns=["_s", "_c"])


def build_location(key: str, pool: ThreadPoolExecutor) -> None:
    loc = get_location(key)
    years = list(range(FIRST_YEAR, LAST_YEAR + 1))
    print(f"[{key}] buoy {loc.buoy} ({loc.buoy_desc}) + tide {loc.tide_station} ({loc.tide_desc})")
    buoy_frames = [f for f in pool.map(lambda y: buoy_year(loc.buoy, y), years) if f is not None and len(f)]
    if not buoy_frames:
        raise SystemExit(f"No buoy data found for {loc.buoy}")
    hourly = to_hourly(pd.concat(buoy_frames).sort_index())
    hourly = hourly[~hourly.index.duplicated()]
    first, last = hourly.index.min(), hourly.index.max()
    tide_years = range(first.year, last.year + 1)
    tide = pd.concat([t for t in pool.map(lambda y: tide_year(loc.tide_station, y), tide_years) if t is not None])
    tide = tide[~tide.index.duplicated()].sort_index()

    full_index = pd.date_range(first, last, freq="h", tz="UTC", name="time")
    data = hourly.reindex(full_index)
    data["tide_m"] = tide.reindex(full_index)
    # nothing useful before the buoy's first reading with any wind/wave data
    data = data.loc[data[["wspd", "wvht", "wtmp"]].notna().any(axis=1).idxmax():]
    path = dataset_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, float_format="%.3f")

    usable = data[["wspd", "wdir", "wvht", "dpd", "wtmp", "tide_m"]].notna().all(axis=1)
    print(f"[{key}] {len(data):,} hours, {data.index.min().date()} to {data.index.max().date()}; "
          f"{usable.sum():,} hours ({usable.sum() / 8766:.1f} years) have every reading -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--location", action="append", default=[], help="location key (repeatable)")
    ap.add_argument("--all", action="store_true", help="every location")
    args = ap.parse_args()
    keys = list(LOCATIONS) if args.all else args.location
    if not keys:
        ap.error("give --location KEY (repeatable) or --all. Keys: " + ", ".join(LOCATIONS))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key in keys:
            build_location(key, pool)


if __name__ == "__main__":
    main()
