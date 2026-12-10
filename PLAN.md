# Wave Model — Plan to Finish

**Goal:** a machine learning model that predicts **wave size** and **wave shape** from **wind**, **tide**, and **water temperature** (how cold or warm the sea is).

**Change from the original plan:** the held-out test year is **2023**, not 2024. The 2024 buoy wind sensor was down for ~90% of the year, leaving only 838 usable hours.

**Status (Dec 10, 2026, second round):** done. Phases A, B (tuning), D (more regions, SoCal focus), E1 (README) and E2 (browser interface) are complete and committed. The rest of this file is the original plan, kept for reference.

What the second round added:
- **Regions:** seven regions (San Francisco plus Santa Barbara/Ventura, Point Conception, Los Angeles, South Bay, Orange County, San Diego), each paired with an offshore NOAA buoy and a local tide station (`locations.py`).
- **All the data:** every year NOAA has published, back to 1985: 1.7 million usable hours in total, up from 105,000. A tolerant parser handles old file formats, and sensor-fault filters remove impossible readings.
- **Tuning:** year-grouped cross-validation over three regions. Extra wind and water-temperature features helped a little (0.8063 → 0.8006). A 15-configuration search found the model on a plateau (best 0.8001), so the faster settings were adopted.
- **Honest testing:** each region holds out its latest complete year, then the shipped model is refit on every hour.
- **Interface:** `ui/index.html` runs the exported trees in the browser and matches Python to within 1e-16.

Possible next steps: weight recent years more heavily; add real-time NOAA wind and tide forecasts (forecast mode, E3); train on nearshore buoys by borrowing wind from a neighbouring station.

---

## 1. What's already done

| Piece | File | Status |
|---|---|---|
| Location settings, wave physics, feature building | `common.py` | ✅ Written |
| Download of NOAA buoy + tide data | `fetch_data.py` | ✅ Written and run |
| 12 years of hourly data (2013–2024, 105,193 hours) | `data/hourly_dataset.csv` | ✅ Built |
| Training, evaluation, charts | `train.py` | ✅ Run, evaluated on 2023 |
| Command-line predictor | `predict.py` | ✅ Tested on normal, edge and out-of-range inputs |
| Python libraries list | `requirements.txt` | ✅ |
| README | `README.md` | ✅ Written |
| Trained model + charts | `models/`, `reports/` | ✅ Generated |
| Network access to NOAA sites | Default environment | ✅ Approved (`www.ndbc.noaa.gov`, `api.tidesandcurrents.noaa.gov`) |

### Data sources
- **NOAA buoy 46026**, 18 nautical miles west of San Francisco. It gives hourly wind speed, gusts and direction, wave height, wave period and water temperature.
- **NOAA tide station 9414290**, Golden Gate. It gives astronomical tide predictions (meters above mean lower low water).
- Coverage: wind 91%, waves 98%, water temperature 90%, tide 100%.

### What the early experiments showed (trained 2013–2022, tested on 2023)
| Target | Result | Plain meaning |
|---|---|---|
| Wave height | R² ≈ 0.58, typical error 0.42 m (baseline 0.66 m) | **Useful.** It beats guessing the average by about a third. |
| Wave period | R² ≈ 0.19 | **Weak.** Long-period swell comes from distant storms that local wind can't see. |
| Steepness → shape | Plunging-vs-spilling AUC ≈ 0.78 (slope 0.03), ≈ 0.83 (slope 0.05) | **Decent.** It ranks risky/hollow days well. |
| Tide alone → height | R² ≈ 0 | Tide doesn't change wave size offshore. That's expected from the physics. |
| Water temp alone → height | R² ≈ 0.09 | Small effect. Cold water tends to go with strong NW winds (upwelling). |
| Wind alone → height | R² ≈ 0.60 | Wind carries almost all of the useful signal. |

### Key design decisions (and why)
1. **Shape = breaker type from the Iribarren number.** It's computed from wave steepness and beach slope: *spilling* (soft, crumbly), *plunging* (hollow, barreling) or *surging*. These are the standard physics categories (Battjes 1974).
2. **The model predicts steepness, not shape directly.** Shape depends on the beach's slope, so predicting steepness lets one model work for any beach: you pass `--beach-slope`.
3. **It predicts a range of steepness instead of a single average.** Average-only prediction always said "spilling", which was useless. Predicting 13 quantiles gives a real **probability** of each shape.
4. **Surface texture (clean / choppy / glassy) is a rule, not the model.** It comes straight from wind direction relative to the beach.
5. **Honest testing.** A whole year (2024) is held out, and the model never sees it in training. We don't use random splits, because neighbouring hours are near-duplicates and would inflate the scores.
6. **Only the requested inputs.** The features come only from wind, tide and water temperature, including their recent history. We don't use past wave readings or the calendar month.

---

## 2. Remaining work: step by step

### Phase A: Finish the core model (≈ 15 min of compute)

- [x] **A1. Run training.** `python train.py`
  - Trains 2 mean models, 4 range models (10th/90th percentile for height and period) and 13 steepness quantile models.
  - Expected time: 2–4 minutes on 4 CPUs.
  - Saves `models/wave_model.joblib`, `reports/metrics.json`, `reports/height_measured_vs_predicted.png` and `reports/input_importance.png`.
- [x] **A2. Sanity-check the metrics** against the early experiments:
  - height R² should be around 0.5–0.6 and typical error around 0.4 m;
  - the 80% "likely range" should actually contain about 75–85% of real values;
  - plunging AUC should be above 0.7;
  - in the importance chart, wind should dominate and tide should be near zero.
- [x] **A3. Look at both charts.** Check for overlapping labels, clipped titles, and that the caveat text is readable.
- [x] **A4. Test `predict.py` with several scenarios**, and check that the answers make physical sense:
  | Scenario | Expect |
  |---|---|
  | Calm, offshore (3 mph from E), cold water | Small waves, glassy/clean |
  | Strong NW wind (25 mph), 48 h of it | Bigger, short-period waves, choppy |
  | Same wind, `--beach-slope 0.08` (reef) | Same height, much higher plunging chance |
  | `--units us` vs metric, same conditions | Identical predictions |
  | Compass (`NW`) vs degrees (`315`) | Identical predictions |
- [x] **A5. Fix any bugs found. ✅ Done: bad direction input now gives a clean message; the "likely" label is now "90% range"; out-of-range inputs trigger a warning.** Likely spots:
  - the edge case where the wind is 0 (gust ratio);
  - range models crossing the mean (already clamped);
  - when a predicted shape probability is 0, the output should show "<2%".

### Phase B: Make it more accurate (optional, ≈ 1–2 h)

- [ ] **B1. Small hyperparameter search.** Try about 10 settings (learning rate, tree size, min leaf size), validate on 2023, then retest once on 2024.
- [ ] **B2. Wind "fetch" features.** NW winds blow over a long stretch of open ocean, so they build bigger waves. Try features like wind × hours blowing from the same direction (duration).
- [ ] **B3. Water-temp trends.** Try 24-hour and 7-day changes, because a sharp drop marks upwelling after strong NW winds.
- [ ] **B4. Feature pruning.** If tide features add nothing, train a "wind + temp" variant and compare. Keep tide in the tool because it was asked for, but say plainly in the README that it doesn't change offshore wave size.
- [ ] **B5. Retrain the final model on all 12 years** after testing, for a little extra accuracy. Keep the 2024 test numbers as the official score.

### Phase C: Make "tide" matter where it really does (optional, ≈ 1 h)

Tide mostly changes **how waves break at the beach**, not how big they are offshore. The buoy can't measure that, so it isn't learnable from this data. Options:
- [ ] **C1.** Add an **optional, clearly labeled rule**: `--break-type sandbar|reef|beach`. At low tide over a sandbar or reef, the effective slope is steeper, so there's a higher chance of plunging. Label it as a rule of thumb, not something the model learned.
- [ ] **C2.** Leave this out and just explain it in the README. This is the simpler, more honest default.

### Phase D: Support other surf spots (optional, ≈ 30 min)

- [ ] **D1.** Move the location settings in `common.py` into a small `locations.json`:
  - SF / Ocean Beach (46026 + 9414290)
  - Half Moon Bay (46012 + 9414131)
  - Monterey (46042 + 9413450)
  - Southern California (46025 + 9410840)
  - East Coast (44025 + 8531680)
- [ ] **D2.** Add a `--location` flag to `fetch_data.py`, `train.py` and `predict.py`, with one saved model per location.
- [ ] **D3.** Check each buoy's data completeness before training. Some, like 46012, have big gaps.

### Phase E: Make it easy to use (optional, ≈ 1 h)

- [x] **E1. Write `README.md`.** It should cover:
  - what it does;
  - a 3-command quick start (`pip install -r requirements.txt`, `python fetch_data.py`, `python train.py`);
  - `predict.py` examples;
  - how to read the output;
  - the accuracy table;
  - the limitations section (below).
- [ ] **E2. Interactive web page.** A page with sliders for wind, direction, tide and water temperature that shows predicted height, period, shape probabilities and surface. Two ways to build it:
  - export a lookup grid of predictions into the page (no server needed), or
  - port the trees to JavaScript.

  Publish it as a private artifact link.
- [ ] **E3. "Forecast mode" (stretch).** Pull NOAA's wind forecast plus tide predictions for the next 3 days and run the model hour by hour to get a surf forecast chart.

### Phase F: Save the work (≈ 5 min)

- [ ] **F1.** Copy the project into the `bairdeley-maker/baird` GitHub repo (currently empty). Leave out the raw data (already in `.gitignore`), since `fetch_data.py` rebuilds it. The trained model file is about 5–15 MB: decide whether to commit it or rebuild it.
- [ ] **F2.** Commit and push. **Only when you say so.**

---

## 3. Limitations to state clearly in the README

1. **Wave height is offshore significant height**, 18 miles out. Waves at the beach can be bigger or smaller depending on the sea floor, and surfers' "face height" often reads 1.5–2× this number.
2. **Local wind can't see distant swell.** A big swell from an Alaskan storm can arrive on a calm day, and the model will miss it. That's why period is predicted poorly.
3. **Tide barely affects offshore wave size.** Its real effect is on how waves break at a specific spot, which this data can't capture.
4. **Water temperature works mostly as a hint.** Cold water goes with strong NW winds, which make bigger waves; it doesn't cause waves itself.
5. **The model is trained on one location.** Using it on another coast needs that coast's data (Phase D).
6. **Shape depends on the beach slope you enter.** The slope is a rough guess unless you know the spot.

---

## 4. Suggested order

**A (must do) → E1 README → F (save to GitHub)**, then whichever optional phases interest you. **B** gives better numbers, **E2** gives a nicer experience, and **D** adds more spots.

Total for the must-do path: about 30 minutes.
