# Results by region

Every score is from a full year the model never saw in training (the most recent year with nearly complete data). The shipped models were then refit on all available hours.

| Region | Buoy | Years of data | Test year | Height error (m) | vs. guessing average | R² | 90% range holds | Period error (s) | vs. average | Plunging AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| San Francisco | 46026 | 41 (1985–2025) | 2023 | 0.42 | 0.66 | 0.56 | 85% | 2.2 | 2.6 | 0.81 |
| Santa Barbara / Ventura | 46053 | 31 (1994–2025) | 2023 | 0.30 | 0.44 | 0.45 | 85% | 2.1 | 2.8 | 0.79 |
| Point Conception / Central Coast | 46054 | 32 (1994–2025) | 2025 | 0.36 | 0.51 | 0.42 | 90% | 2.2 | 2.6 | 0.75 |
| Los Angeles (Santa Monica Bay) | 46025 | 41 (1985–2025) | 2025 | 0.20 | 0.29 | 0.52 | 91% | 2.4 | 2.8 | 0.78 |
| South Bay / Palos Verdes | 46025 | 41 (1985–2025) | 2025 | 0.20 | 0.29 | 0.52 | 91% | 2.4 | 2.8 | 0.78 |
| Orange County | 46086 | 23 (2003–2025) | 2024 | 0.29 | 0.43 | 0.54 | 87% | 2.3 | 2.5 | 0.70 |
| San Diego | 46086 | 23 (2003–2025) | 2024 | 0.29 | 0.43 | 0.55 | 87% | 2.3 | 2.5 | 0.70 |

## Biggest waves

Averaging models smooth out extremes. For the largest 5% of waves in each test year:

| Region | Big-wave cutoff (m) | Measured average (m) | Predicted average (m) |
|---|---|---|---|
| San Francisco | ≥ 3.3 | 4.01 | 2.92 |
| Santa Barbara / Ventura | ≥ 2.21 | 2.87 | 1.86 |
| Point Conception / Central Coast | ≥ 3.55 | 4.02 | 2.53 |
| Los Angeles (Santa Monica Bay) | ≥ 2.03 | 2.33 | 2.18 |
| South Bay / Palos Verdes | ≥ 2.03 | 2.33 | 2.18 |
| Orange County | ≥ 2.66 | 3.17 | 2.53 |
| San Diego | ≥ 2.66 | 3.17 | 2.53 |

## What drives the predictions

Drop in R² (wave height) when each input group is scrambled. Bigger = the model leans on it more.

| Region | Wind | Tide | Water temperature |
|---|---|---|---|
| San Francisco | 0.92 | 0.003 | 0.031 |
| Santa Barbara / Ventura | 0.68 | 0.003 | 0.053 |
| Point Conception / Central Coast | 0.60 | 0.002 | 0.094 |
| Los Angeles (Santa Monica Bay) | 1.06 | 0.005 | 0.064 |
| South Bay / Palos Verdes | 1.06 | 0.007 | 0.063 |
| Orange County | 0.88 | 0.000 | 0.073 |
| San Diego | 0.87 | 0.002 | 0.075 |
