"""The surf regions the model is trained for.

Each region pairs an offshore NOAA buoy (wind, waves, water temperature) with a nearby
NOAA tide station. `facing` is the compass direction the coast faces out to sea; it is
used to split the wind into onshore / offshore / along-shore parts. `slope` is a typical
beach slope used to judge breaker shape (users can override it per spot).

Buoys were picked by measuring how many years of complete wind + wave + water-temperature
data each one has. The nearshore wave-only buoys (46221-46232) have no wind sensor.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Location:
    key: str
    name: str
    spots: str
    buoy: str
    buoy_desc: str
    tide_station: str
    tide_desc: str
    facing: int          # compass degrees the coast faces
    slope: float = 0.03


LOCATIONS = {loc.key: loc for loc in [
    Location("san-francisco", "San Francisco", "Ocean Beach, Pacifica, Linda Mar",
             "46026", "18 nm W of San Francisco", "9414290", "San Francisco (Golden Gate)", 270),
    Location("santa-barbara", "Santa Barbara / Ventura", "Rincon, Santa Barbara, Ventura, Oxnard",
             "46053", "East Santa Barbara Channel", "9411340", "Santa Barbara", 180),
    Location("point-conception", "Point Conception / Central Coast",
             "Jalama, Point Conception, Pismo Beach, Avila",
             "46054", "West Santa Barbara Channel", "9412110", "Port San Luis", 250),
    Location("los-angeles", "Los Angeles (Santa Monica Bay)",
             "Malibu, Santa Monica, Venice, Topanga",
             "46025", "Santa Monica Basin", "9410840", "Santa Monica", 200),
    Location("south-bay", "South Bay / Palos Verdes",
             "El Porto, Manhattan Beach, Hermosa, Redondo, Palos Verdes",
             "46025", "Santa Monica Basin", "9410660", "Los Angeles (outer harbor)", 235),
    Location("orange-county", "Orange County",
             "Huntington Beach, Newport, Laguna, Trestles, San Clemente",
             "46086", "San Clemente Basin", "9410580", "Newport Beach", 225),
    Location("san-diego", "San Diego",
             "Oceanside, Encinitas, Black's, Windansea, Pacific Beach",
             "46086", "San Clemente Basin", "9410230", "La Jolla (Scripps Pier)", 250),
]}

DEFAULT_LOCATION = "san-francisco"
FIRST_YEAR = 1985     # earliest year tried; each buoy's own start is found automatically
LAST_YEAR = 2025      # newest full-year file NOAA has published


def get_location(key: str) -> Location:
    if key not in LOCATIONS:
        raise SystemExit(f"Unknown location '{key}'. Choose one of: {', '.join(LOCATIONS)}")
    return LOCATIONS[key]
