# Wave Model

Predicts **wave size**, **wave period** and **wave shape** (spilling, plunging or surging)
from **wind**, **tide** and **water temperature** for seven California surf regions.
It's trained on up to 41 years of NOAA buoy records and comes with a browser interface.

![Surf wave predictor interface](reports/ui_screenshot.png)

## Use the interface

**Open it as a Claude artifact:** https://claude.ai/artifact/1oWoqRnYfycByhfSKSJDLX

Nothing to install: the page loads the trained models and runs them in your browser. It's
private to its owner until shared from the artifact's page on claude.ai.

To rebuild the artifact after retraining, run `python export_ui.py`, then publish the contents
of `ui/` (`index.html`, `engine.js` and everything in `ui/models/`) as the artifact's files.

Pick a region, set the wind, tide and water temperature, and the prediction updates
as you move the controls. It shows the wave drawn to scale beside a 6 ft surfer, the 90%
range, the period, the odds of each breaker shape and the surface conditions. Everything runs
in your browser.

## Regions

| Key | Region | Spots | Buoy | Tide station |
|---|---|---|---|---|
| `san-francisco` | San Francisco | Ocean Beach, Pacifica, Linda Mar | 46026 | San Francisco (Golden Gate) |
| `santa-barbara` | Santa Barbara / Ventura | Rincon, Santa Barbara, Ventura, Oxnard | 46053 | Santa Barbara |
| `point-conception` | Point Conception / Central Coast | Jalama, Point Conception, Pismo, Avila | 46054 | Port San Luis |
| `los-angeles` | Los Angeles (Santa Monica Bay) | Malibu, Santa Monica, Venice, Topanga | 46025 | Santa Monica |
| `south-bay` | South Bay / Palos Verdes | El Porto, Manhattan, Hermosa, Redondo, PV | 46025 | Los Angeles |
| `orange-county` | Orange County | Huntington, Newport, Laguna, Trestles, San Clemente | 46086 | Newport Beach |
| `san-diego` | San Diego | Oceanside, Encinitas, Black's, Windansea, PB | 46086 | La Jolla |

The buoys were chosen by measuring how many years of complete wind, wave and water-temperature
data each one has. The nearshore buoys (46221–46232) measure waves but have no wind sensor, so
they can't be used.

## Command line

```bash
python predict.py --list-locations
python predict.py --location los-angeles --wind-speed 12 --wind-dir W --tide 3 --water-temp 64 --units us
python predict.py --location san-diego --wind-speed 3 --wind-dir NE --tide 1 --water-temp 17 --beach-slope 0.08
```

| Flag | Meaning |
|---|---|
| `--location` | Region key from the table above (default `san-francisco`) |
| `--wind-speed` | Current wind speed (m/s, or mph with `--units us`) |
| `--wind-dir` | Direction the wind blows **from**: degrees, or a compass point like `NW` |
| `--tide` | Tide height above mean lower low water (m, or ft with `--units us`) |
| `--water-temp` | Sea surface temperature (°C, or °F with `--units us`) |
| `--tide-trend` | `rising`, `falling` or `slack` |
| `--water-temp-change` | Change over the past 2 days (a sudden drop means upwelling) |
| `--wind-speed-24h`, `--wind-dir-24h` | Average wind over the past day (defaults to current wind) |
| `--beach-slope` | Slope where the waves break: flat sand 0.02, typical 0.03, steep 0.05, reef 0.08 |
| `--beach-facing` | Direction your beach faces (defaults to the region's coastline) |

## Rebuild everything

```bash
python fetch_data.py --all     # download every year NOAA has (about 1.5 min, cached)
python tune.py features        # optional: compare feature sets (about 4 min)
python tune.py params          # optional: search model settings (about 20 min)
python train.py --all          # train all regions (about 45 min)
python summarize.py            # cross-region results -> reports/summary.md
python export_ui.py            # pack models for the browser -> ui/models/
python test_engine.py          # check browser and Python predictions agree (needs Node.js)
```

## How it works

1. **Data.** Hourly wind, wave and water temperature from each region's offshore NOAA buoy,
   using every year NOAA has published (from 1985 for San Francisco and Los Angeles), plus
   astronomical tide predictions from a nearby tide station. Old NOAA files change format over
   the decades, so `ndbc_parse.py` reads them tolerantly and drops impossible readings: water at
   0 °C, wave heights of 0, gusts below the mean wind.
2. **Features.** These come only from wind, tide and water temperature, including history: wind
   averaged over 6 to 120 hours, wind energy (speed²), how steady the wind direction has been,
   onshore and along-shore components, tide height, direction and spring/neap range, and water
   temperature trends (1, 2 and 7 days, plus the difference from its 30-day average). Wave
   readings are never inputs.
3. **Models.** Gradient-boosted decision trees (scikit-learn `HistGradientBoostingRegressor`)
   for mean height and period, their 5th and 95th percentiles (the 90% range), and 13
   quantiles of wave steepness.
4. **Shape.** Breaker type comes from the Iribarren number, `slope / sqrt(H / L0)`, with the
   Battjes (1974) thresholds. Predicting steepness rather than shape lets you set the slope for
   your own break.
5. **Tuning.** Cross-validation by whole years across three regions. Each region's test year
   is excluded from tuning, and random hours are never used, because neighbouring hours are
   near-duplicates.
   - **Features:** the extra wind and water-temperature features beat the original set
     (0.8006 vs 0.8063, error relative to guessing the average; lower is better).
   - **Settings:** 15 configurations scored 0.8001–0.8116. The model is on a plateau, larger
     trees overfit, and the chosen settings also train fastest (`tuned_params.json`).
6. **Testing.** Each region holds out its most recent year with at least 90% complete data.
   After testing, the shipped model is refit on every hour, including the test year.

## Results

See `reports/summary.md` for the full table, and `reports/<region>/` for each region's charts.

Height and period errors are typical (mean absolute) errors on the held-out year.

| Region | Buoy | Years of data | Test year | Height error (m) | vs. guessing average | R² | 90% range holds | Period error (s) | vs. average | Plunging AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| San Francisco | 46026 | 41 (1985–2025) | 2023 | 0.42 | 0.66 | 0.56 | 85% | 2.2 | 2.6 | 0.81 |
| Santa Barbara / Ventura | 46053 | 31 (1994–2025) | 2023 | 0.30 | 0.44 | 0.45 | 85% | 2.1 | 2.8 | 0.79 |
| Point Conception / Central Coast | 46054 | 32 (1994–2025) | 2025 | 0.36 | 0.51 | 0.42 | 90% | 2.2 | 2.6 | 0.75 |
| Los Angeles (Santa Monica Bay) | 46025 | 41 (1985–2025) | 2025 | 0.20 | 0.29 | 0.52 | 91% | 2.4 | 2.8 | 0.78 |
| South Bay / Palos Verdes | 46025 | 41 (1985–2025) | 2025 | 0.20 | 0.29 | 0.52 | 91% | 2.4 | 2.8 | 0.78 |
| Orange County | 46086 | 23 (2003–2025) | 2024 | 0.29 | 0.43 | 0.54 | 87% | 2.3 | 2.5 | 0.70 |
| San Diego | 46086 | 23 (2003–2025) | 2024 | 0.29 | 0.43 | 0.55 | 87% | 2.3 | 2.5 | 0.70 |

![Wave-height error by region](reports/summary.png)

**Biggest waves** (largest 5% in each test year):

| Region | Big-wave cutoff (m) | Measured average (m) | Predicted average (m) |
|---|---|---|---|
| San Francisco | ≥ 3.3 | 4.01 | 2.92 |
| Santa Barbara / Ventura | ≥ 2.21 | 2.87 | 1.86 |
| Point Conception / Central Coast | ≥ 3.55 | 4.02 | 2.53 |
| Los Angeles (Santa Monica Bay) | ≥ 2.03 | 2.33 | 2.18 |
| South Bay / Palos Verdes | ≥ 2.03 | 2.33 | 2.18 |
| Orange County | ≥ 2.66 | 3.17 | 2.53 |
| San Diego | ≥ 2.66 | 3.17 | 2.53 |

**What drives it:** wind dominates everywhere. Water temperature adds a little, most at Point Conception, where upwelling is strongest. Tide adds almost nothing to offshore wave size.

## Limitations

1. **Height is offshore significant height**, not what you'll see at the beach. Surfers' face
   height usually reads 1.5–2× the buoy number, and local sandbars, reefs and shadowing by the
   Channel Islands change it further.
2. **The biggest waves are underpredicted.** An averaging model smooths out extremes. For the
   largest 5% of waves, predictions fall well short (see the table). Treat the top of the
   90% range as a floor during storms.
3. **Local wind can't see distant swell.** Southern California's summer south swells come from
   storms thousands of miles away, so period and swell-driven days are predicted poorly.
4. **Tide barely changes offshore wave size.** Its real effect is on how waves break at a
   particular spot, which buoy data can't capture.
5. **Water temperature is a hint, not a cause.** Cold water tends to come with strong NW wind
   (upwelling), which builds waves.
6. **Two regions share a buoy with a neighbour.** Los Angeles and South Bay share 46025, and
   Orange County and San Diego share 46086. Their differences come from the local tide and
   coastline direction, not from different wave measurements.
7. **More years didn't make San Francisco sharper.** On the 2023 test, 41 years of data gives
   a typical error of 0.42 m versus 0.41 m with 12 years. The extra years did make the 90% range
   more trustworthy (85% coverage versus 81%).

## Files

| File | Purpose |
|---|---|
| `locations.py` | Regions: buoy, tide station, coastline direction |
| `ndbc_parse.py` | Tolerant reader for NOAA buoy files with sensor-fault filters |
| `fetch_data.py` | Downloads and cleans NOAA data |
| `common.py` | Wave physics, features, shared paths |
| `tune.py` | Cross-validated feature and settings search |
| `train.py` | Trains, tests on a held-out year, refits on all data, writes charts |
| `predict.py` | Command-line predictor |
| `summarize.py` | Cross-region results table and chart |
| `export_ui.py` | Packs models for the browser |
| `test_engine.py` | Checks browser predictions match Python |
| `ui/` | Browser interface (`index.html`, `engine.js`, `models/`) |
| `models/` | Trained models (`<region>.joblib`) |
| `reports/` | Metrics, charts, tuning results, summary |
| `PLAN.md` | Project plan and status |

## Data sources

- NOAA National Data Buoy Center, historical standard meteorological data for buoys 46026,
  46053, 46054, 46025 and 46086.
- NOAA CO-OPS tide predictions for stations 9414290, 9411340, 9412110, 9410840, 9410660,
  9410580 and 9410230.
