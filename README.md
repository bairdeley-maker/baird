# Wave Model

Predicts **wave size**, **wave period**, and **wave shape** (spilling, plunging or surging)
from **wind**, **tide**, and **water temperature**, using 12 years of real measurements
from a NOAA buoy off San Francisco.

## Quick start

```bash
pip install -r requirements.txt
python fetch_data.py      # downloads NOAA buoy + tide data into data/ (needs internet)
python train.py           # trains the model, saves models/wave_model.joblib and reports/
```

Then predict:

```bash
python predict.py --wind-speed 15 --wind-dir NW --tide 4 --water-temp 54 --units us
python predict.py --wind-speed 3 --wind-dir E --tide 1 --water-temp 52 --units us
python predict.py --wind-speed 8 --wind-dir W --tide 1 --water-temp 13 --beach-slope 0.06
```

### Inputs

| Flag | Meaning |
|---|---|
| `--wind-speed` | Current wind speed (m/s, or mph with `--units us`) |
| `--wind-dir` | Direction the wind blows **from**: degrees, or a compass point like `NW` |
| `--tide` | Tide height above mean lower low water (m, or ft with `--units us`) |
| `--water-temp` | Sea surface temperature (°C, or °F with `--units us`) |
| `--tide-trend` | `rising`, `falling` or `slack` (default `slack`) |
| `--water-temp-change` | Change in water temperature over the past 2 days (optional) |
| `--wind-speed-24h`, `--wind-dir-24h` | Average wind over the past day (optional; defaults to current wind) |
| `--gust` | Gust speed (optional; defaults to a typical gust for that wind) |
| `--beach-slope` | Slope of the beach or reef the waves break on (default 0.03). Flat sand ≈ 0.02, typical beach 0.03, steep beach or reef 0.05–0.1 |
| `--beach-facing` | Direction the beach faces out to sea (default `W`, which suits Ocean Beach, SF) |

### Reading the output

```
  Wave height    9.1 ft (2.8 m)    90% range 6.9–11.4 ft (2.1–3.5 m)
  Wave period    9.9 s              90% range 7–15 s  -> mid-period swell
  Wave shape    PLUNGING   (plunging 61%, spilling 39%, surging <2%)
  Wave surface  onshore -> choppy, blown-out
```

- **Wave height** is significant wave height at the buoy, 18 nautical miles out: the average of the
  biggest third of waves. Surfers' "face height" usually reads 1.5–2× this number.
- **90% range** is the band the model expects the real value to fall in 9 times out of 10.
- **Shape** gives the probability of each breaker type. *Spilling* is soft and crumbly; *plunging*
  is hollow and barrel-forming; *surging* rushes up the beach without breaking.
- **Surface** is a rule based on wind direction relative to the beach: offshore wind (land to sea)
  keeps faces clean, onshore wind (sea to land) makes them choppy.
- A **WARNING** appears when an input is outside the range seen in training. Predictions there are
  extrapolations and less reliable.

## How it works

1. **Data.** Hourly wind, wave and water temperature from NOAA buoy 46026, plus astronomical tide
   predictions from the Golden Gate tide station (9414290). About 105,000 hours from 2013–2024.
2. **Features.** Only wind, tide and water temperature are used, including their recent history
   (6, 24 and 48 hours of wind; 48-hour water temperature change; tide height, direction and range).
   Wave readings are never used as inputs.
3. **Models.** Gradient-boosted decision trees (scikit-learn `HistGradientBoostingRegressor`):
   - mean wave height and mean period;
   - 5th and 95th percentile of wave height and period, giving the 90% range;
   - 13 quantiles of wave steepness (wave height ÷ deep-water wavelength).
4. **Shape.** Breaker type comes from the Iribarren number, `slope / sqrt(H / L0)`, using the
   standard thresholds from Battjes (1974). Predicting steepness rather than shape lets one model
   serve any beach, because you supply the slope.
5. **Testing.** The whole of **2023** is held out and never used in training. Random splits are not
   used, because neighbouring hours are near-duplicates and would inflate the scores.

## Accuracy on the held-out year (2023)

| Target | Result | Compared with guessing the average |
|---|---|---|
| Wave height | Typical error **0.41 m**, R² **0.59** | 0.66 m error |
| Wave height 90% range | Contains **81%** of real values (target ≈ 90%) | — |
| Wave period | Typical error **2.3 s**, R² **0.19** | 2.6 s error |
| Breaker shape (plunging vs spilling) | AUC **0.79**; plunging in the top-10% most likely hours: **24%** of the time, vs 10% overall | Brier score 0.085 vs 0.093 baseline |

Measured on 8,751 hours. Full numbers are in `reports/metrics.json`.

**Input importance** (`reports/input_importance.png`): wind explains almost all of the useful
signal for wave height. Tide adds essentially nothing to offshore height. Water temperature adds
a little.

## Limitations

1. **Wave height is offshore significant height**, not the size you'll see at the beach. Surfers'
   face height usually reads 1.5–2× the buoy number.
2. **Storm peaks are underpredicted.** The model smooths out the biggest waves. In the 2023 test,
   the largest storm waves (around 7 m) were predicted at about 4.6 m. Treat the top end of the
   range as a floor, not a ceiling.
3. **Local wind can't see distant swell.** A big swell from a far-off storm can arrive on a calm day,
   and the model won't know about it. That's why period is predicted poorly, and why period's R²
   is low.
4. **Tide barely affects offshore wave size.** Its real effect is on how waves break over a
   particular sandbar or reef, which buoy data can't capture. `--beach-slope` is a rough stand-in.
5. **Water temperature is a hint, not a cause.** Cold water tends to come with strong NW winds (the
   upwelling season), which build bigger waves. It doesn't make waves itself.
6. **Trained on one location.** Using it on another coast needs that coast's data.
7. **Shape depends on the slope you enter.** Unless you know the spot, the slope is a guess.
8. **Extremes are extrapolated.** Winds above about 20 m/s (45 mph) and water temperatures outside
   the training range are outside what the model has seen. The tool warns when this happens.
9. **Data gaps.** Buoy 46026's wind sensor was down for most of 2024, so 2024 wasn't used as a test
   year. The training data still includes the hours that were recorded that year.

## Files

| File | Purpose |
|---|---|
| `common.py` | Location settings, wave physics, feature building |
| `fetch_data.py` | Downloads and cleans NOAA data |
| `train.py` | Trains the models, evaluates on 2023, saves the model and charts |
| `predict.py` | Command-line predictor |
| `PLAN.md` | Project plan and status |
| `models/wave_model.joblib` | Trained model (generated) |
| `reports/` | Metrics and charts (generated) |
| `data/` | Downloaded and cleaned data (generated) |

## Data sources

- NOAA National Data Buoy Center, station 46026 (San Francisco): historical standard meteorological data.
- NOAA Center for Operational Oceanographic Products and Services (CO-OPS), station 9414290
  (Golden Gate): tide predictions.
