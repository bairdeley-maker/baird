"""Shared settings, wave physics and feature engineering for the wave model.

Everything that both training and prediction need lives here, so the features
the model is trained on are built exactly the same way when you ask it for a
prediction.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Location settings. Change these to model a different coast.
# ---------------------------------------------------------------------------
BUOY_ID = "46026"            # NOAA buoy 18 nm west of San Francisco
BUOY_NAME = "San Francisco (NDBC 46026)"
TIDE_STATION = "9414290"     # NOAA tide station: San Francisco, Golden Gate
YEARS = list(range(2013, 2025))
TEST_YEAR = 2023             # held out completely; the model never sees it in training.
                             # 2023 has wind for 99.9% of hours. 2024 has wind for only
                             # ~10% (sensor outage), so it can't serve as a fair test.

# The beach the "shape" is judged for. Ocean Beach, SF faces roughly west.
BEACH_FACING_DEG = 270       # compass direction the beach faces out to sea
BEACH_SLOPE = 0.03           # typical sand-beach slope (rise / run)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DATASET_PATH = ROOT / "data" / "hourly_dataset.csv"
MODEL_PATH = ROOT / "models" / "wave_model.joblib"
REPORT_DIR = ROOT / "reports"

G = 9.81

# ---------------------------------------------------------------------------
# Wave physics: how "shape" is defined
# ---------------------------------------------------------------------------
# Breaker type comes from the Iribarren number (surf-similarity parameter):
#     xi = slope / sqrt(H / L0),   L0 = g T^2 / (2 pi)   (deep-water wavelength)
# Small xi  -> waves crumble gradually from the top ("spilling", soft/mushy).
# Medium xi -> the lip throws forward ("plunging", hollow/barreling).
# Large xi  -> the wave surges up the beach without really breaking.
# Thresholds from Battjes (1974).
SHAPES = ["spilling", "plunging", "surging"]
SHAPE_DESCRIPTIONS = {
    "spilling": "Spilling: crumbly, soft wave that breaks gently from the top down. Good for longboards and beginners.",
    "plunging": "Plunging: steep, hollow wave whose lip throws out. Can barrel and hits hard.",
    "surging": "Surging: the wave rushes up the beach without really breaking.",
}


def deep_water_wavelength(period_s):
    return G * np.asarray(period_s, dtype=float) ** 2 / (2 * math.pi)


def iribarren(height_m, period_s, slope=BEACH_SLOPE):
    h = np.asarray(height_m, dtype=float)
    l0 = deep_water_wavelength(period_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        return slope / np.sqrt(h / l0)


def shape_from_iribarren(xi):
    xi = np.asarray(xi, dtype=float)
    out = np.where(xi < 0.5, "spilling", np.where(xi < 3.3, "plunging", "surging"))
    return np.where(np.isnan(xi), None, out)


def swell_type(period_s: float) -> str:
    if period_s >= 13:
        return "long-period groundswell (lined-up, powerful sets)"
    if period_s >= 9:
        return "mid-period swell"
    return "short-period wind swell (choppy, closely spaced waves)"


def surface_condition(wind_speed_ms: float, wind_from_deg: float,
                      facing_deg: float = BEACH_FACING_DEG) -> str:
    """How the wave face looks, from the local wind alone (a rule, not the model).

    Offshore wind (blowing from land to sea) holds the face up and keeps it clean.
    Onshore wind (sea to land) knocks the top over and makes it choppy.
    """
    if wind_speed_ms < 2.0:
        return "glassy (almost no wind)"
    # angle between where the wind comes from and where the beach faces
    diff = (wind_from_deg - facing_deg + 180) % 360 - 180
    if abs(diff) <= 45:
        kind = "onshore -> choppy, blown-out"
    elif abs(diff) >= 135:
        kind = "offshore -> clean, hollower faces"
    else:
        kind = "cross-shore -> textured, a bit bumpy"
    if wind_speed_ms < 5 and "onshore" in kind:
        kind = "light onshore -> slightly textured"
    if wind_speed_ms > 12 and "offshore" in kind:
        kind = "strong offshore -> clean but hard to paddle into"
    return kind


# ---------------------------------------------------------------------------
# Features: built only from wind, tide and water temperature
# ---------------------------------------------------------------------------
WIND_WINDOWS = (6, 24, 48)  # hours of wind history

FEATURE_GROUPS = {
    "wind": ["wspd", "gst", "wind_e", "wind_n", "onshore", "alongshore"]
    + [f"{name}_{w}h" for w in WIND_WINDOWS for name in ("wspd_mean", "wind_e_mean", "wind_n_mean")]
    + ["wspd_max_24h"],
    "tide": ["tide_m", "tide_rate", "tide_range"],
    "water_temp": ["wtmp", "wtmp_change_48h"],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def wind_components(speed, from_deg, facing_deg=BEACH_FACING_DEG):
    """Split wind into compass components and beach-relative components.

    wind_e / wind_n: how strongly the wind comes FROM the east / north.
    onshore: positive when blowing from sea toward the beach.
    alongshore: wind running parallel to the beach.
    """
    rad = np.deg2rad(from_deg)
    rel = np.deg2rad(np.asarray(from_deg, dtype=float) - facing_deg)
    return {
        "wind_e": speed * np.sin(rad),
        "wind_n": speed * np.cos(rad),
        "onshore": speed * np.cos(rel),
        "alongshore": speed * np.sin(rel),
    }


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Turn an hourly table of raw readings into model features.

    `hourly` needs a continuous hourly DatetimeIndex and the columns
    wspd (m/s), gst (m/s), wdir (deg, direction wind comes from),
    tide_m (m above MLLW) and wtmp (deg C). Missing hours are allowed.
    Rolling windows only look backwards in time, except for tide, which is
    astronomical and known in advance.
    """
    df = pd.DataFrame(index=hourly.index)
    df["wspd"] = hourly["wspd"]
    df["gst"] = hourly["gst"]
    for k, v in wind_components(hourly["wspd"], hourly["wdir"]).items():
        df[k] = v
    for w in WIND_WINDOWS:
        minp = max(1, w // 2)
        df[f"wspd_mean_{w}h"] = df["wspd"].rolling(w, min_periods=minp).mean()
        df[f"wind_e_mean_{w}h"] = df["wind_e"].rolling(w, min_periods=minp).mean()
        df[f"wind_n_mean_{w}h"] = df["wind_n"].rolling(w, min_periods=minp).mean()
    df["wspd_max_24h"] = df["wspd"].rolling(24, min_periods=12).max()

    tide = hourly["tide_m"]
    df["tide_m"] = tide
    df["tide_rate"] = (tide.shift(-1) - tide.shift(1)) / 2.0           # m per hour, + = rising
    df["tide_range"] = (tide.rolling(25, center=True, min_periods=13).max()
                        - tide.rolling(25, center=True, min_periods=13).min())  # spring vs neap

    df["wtmp"] = hourly["wtmp"]
    df["wtmp_change_48h"] = hourly["wtmp"] - hourly["wtmp"].shift(48)
    return df[FEATURES]
