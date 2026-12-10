"""Download real ocean measurements from NOAA and build one hourly table.

Sources
- NOAA National Data Buoy Center (NDBC), historical standard meteorological data:
  wind speed, gusts, wind direction, wave height, wave period, water temperature.
- NOAA CO-OPS tide predictions for a nearby tide station (hourly, metres above MLLW).

Run:  python fetch_data.py
Output: data/hourly_dataset.csv
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from common import BUOY_ID, DATASET_PATH, RAW_DIR, TIDE_STATION, YEARS

NDBC_URL = "https://www.ndbc.noaa.gov/data/historical/stdmet/{buoy}h{year}.txt.gz"
TIDE_URL = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=predictions"
            "&station={station}&begin_date={year}0101&end_date={year}1231&datum=MLLW"
            "&units=metric&time_zone=gmt&interval=h&format=json&application=wave_model")

MISSING = {"WDIR": 999, "WSPD": 99, "GST": 99, "WVHT": 99, "DPD": 99, "APD": 99,
           "MWD": 999, "WTMP": 999}


def download(url: str, dest) -> bytes:
    if dest.exists():
        return dest.read_bytes()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            dest.write_bytes(data)
            return data
        except Exception as exc:  # network hiccup: back off and retry
            if attempt == 3:
                raise
            print(f"  retrying {url} ({exc})", file=sys.stderr)
            time.sleep(2 ** attempt)


def load_buoy_year(year: int) -> pd.DataFrame:
    raw = download(NDBC_URL.format(buoy=BUOY_ID, year=year), RAW_DIR / f"{BUOY_ID}h{year}.txt.gz")
    text = gzip.decompress(raw).decode()
    lines = text.splitlines()
    header = lines[0].lstrip("#").split()
    df = pd.read_csv(io.StringIO("\n".join(lines[2:])), sep=r"\s+", header=None, names=header)
    df["time"] = pd.to_datetime(dict(year=df["YY"], month=df["MM"], day=df["DD"],
                                     hour=df["hh"], minute=df["mm"]), utc=True)
    for col, bad in MISSING.items():
        df.loc[df[col] >= bad, col] = np.nan
    return df[["time", "WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD", "WTMP"]]


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Average the 10-minute readings into hourly values (directions as vectors)."""
    df = df.copy()
    df["hour"] = df["time"].dt.floor("h")
    rad = np.deg2rad(df["WDIR"])
    df["_s"], df["_c"] = np.sin(rad), np.cos(rad)
    agg = df.groupby("hour").agg(
        wspd=("WSPD", "mean"), gst=("GST", "mean"), _s=("_s", "mean"), _c=("_c", "mean"),
        wvht=("WVHT", "mean"), dpd=("DPD", "mean"), apd=("APD", "mean"), wtmp=("WTMP", "mean"),
    )
    agg["wdir"] = (np.rad2deg(np.arctan2(agg["_s"], agg["_c"])) + 360) % 360
    return agg.drop(columns=["_s", "_c"])


def load_tide_year(year: int) -> pd.Series:
    raw = download(TIDE_URL.format(station=TIDE_STATION, year=year),
                   RAW_DIR / f"tide_{TIDE_STATION}_{year}.json")
    preds = json.loads(raw)["predictions"]
    s = pd.Series([float(p["v"]) for p in preds],
                  index=pd.to_datetime([p["t"] for p in preds], utc=True), name="tide_m")
    return s


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    buoy, tides = [], []
    for year in YEARS:
        print(f"{year}: buoy {BUOY_ID} + tide station {TIDE_STATION}")
        buoy.append(load_buoy_year(year))
        tides.append(load_tide_year(year))
    hourly = to_hourly(pd.concat(buoy, ignore_index=True))
    tide = pd.concat(tides).sort_index()
    tide = tide[~tide.index.duplicated()]

    full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", tz="UTC")
    data = hourly.reindex(full_index)
    data["tide_m"] = tide.reindex(full_index)
    data.index.name = "time"
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DATASET_PATH, float_format="%.3f")

    print(f"\nSaved {len(data):,} hours to {DATASET_PATH}")
    print("Share of hours with each reading:")
    print((data.notna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
