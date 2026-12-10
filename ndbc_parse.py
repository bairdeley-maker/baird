"""Tolerant parser for NOAA NDBC historical "standard meteorological" files.

The files changed format over the decades and are not always self-consistent:
- years before 2000 use two-digit years (``YY``), later ones ``YYYY`` or ``#YY``;
- older files have no minute column;
- some headers list a TIDE column that the data rows do not have, or rows in one
  file have different numbers of columns.

So instead of trusting the header, each line is split on whitespace and mapped to the
header names that line actually has.
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

KEEP = ["WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD", "WTMP"]
# values at or above these mean "not measured"
MISSING_AT = {"WDIR": 999, "WSPD": 99, "GST": 99, "WVHT": 99, "DPD": 99, "APD": 99,
              "MWD": 999, "WTMP": 999}
RENAMES = {"WD": "WDIR", "BAR": "PRES", "YYYY": "YY", "YEAR": "YY"}
# Physically plausible ranges for these coasts. Readings outside are sensor faults
# (for example a water temperature of 0.00 C was logged for a stretch in 2010-2014).
PLAUSIBLE = {"WDIR": (0, 360), "WSPD": (0, 50), "GST": (0, 60), "WVHT": (0, 25),
             "DPD": (2, 30), "APD": (2, 25), "MWD": (0, 360), "WTMP": (3, 35)}


def parse_stdmet(raw: bytes) -> pd.DataFrame:
    """Return a frame indexed by UTC time with the columns in KEEP (NaN where missing)."""
    try:
        text = gzip.decompress(raw).decode("latin1")
    except OSError:
        text = raw.decode("latin1")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return pd.DataFrame(columns=KEEP, index=pd.DatetimeIndex([], tz="UTC"))
    header = [RENAMES.get(h, h) for h in lines[0].lstrip("#").split()]
    width = len(header)
    rows = []
    for ln in lines:
        parts = ln.split()
        if not parts or not parts[0].lstrip("-").isdigit():
            continue                      # header / units lines
        parts = parts[:width] + ["nan"] * (width - len(parts))
        rows.append(parts)
    if not rows:
        return pd.DataFrame(columns=KEEP, index=pd.DatetimeIndex([], tz="UTC"))
    df = pd.DataFrame(rows, columns=header).apply(pd.to_numeric, errors="coerce")
    year = df["YY"].astype(float)
    year = np.where(year < 100, np.where(year >= 70, 1900 + year, 2000 + year), year)
    minute = df["mm"] if "mm" in df else 0
    time = pd.to_datetime({"year": year, "month": df["MM"], "day": df["DD"],
                           "hour": df["hh"], "minute": minute}, errors="coerce", utc=True)
    out = pd.DataFrame(index=pd.DatetimeIndex(time, name="time"))
    for col in KEEP:
        vals = df[col].to_numpy(dtype=float) if col in df else np.full(len(df), np.nan)
        vals = np.where(vals >= MISSING_AT[col], np.nan, vals)
        lo, hi = PLAUSIBLE[col]
        out[col] = np.where((vals < lo) | (vals > hi), np.nan, vals)
    out["GST"] = np.fmax(out["GST"], out["WSPD"])        # a gust can't be below the mean wind
    return out[out.index.notna()]
