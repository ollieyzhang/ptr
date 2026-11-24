**place_large_cam: reward models per gain setup (all clips of the setup)**
| Setup / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| actual / F/T only | 128 | 99.2% | 0.181 | 0 | 1 | nan / 0.0 | 0.002 | 0.0 |
| actual / Vision only | 128 | 93.8% | 0.068 | 8 | 0 | nan / 1.0 | 0.026 | 5.5 |
| actual / Vision + F/T | 128 | 100.0% | 0.064 | 0 | 0 | nan / 0.0 | 0.024 | 0.0 |
| actual / F/T only (no pose) | 128 | 89.8% | 0.216 | 1 | 12 | nan / 1.0 | 0.024 | 1.4 |
| nominal_eval / F/T only | 551 | 96.0% | 0.175 | 5 | 17 | 5.5 / 0.0 | 0.020 | 2.1 |
| nominal_eval / Vision only | 551 | 90.9% | 0.079 | 45 | 5 | 2.0 / 1.0 | 0.034 | 5.6 |
| nominal_eval / Vision + F/T | 551 | 98.0% | 0.040 | 7 | 4 | 2.0 / 0.5 | 0.018 | 1.4 |
| nominal_eval / F/T only (no pose) | 551 | 84.2% | 0.170 | 67 | 20 | 4.0 / 0.5 | 0.014 | 1.9 |

**place_large_cam: per gain setup and replayed action**
| Setup / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| actual / both / F/T only | 69 | 98.6% | 0.097 | 0 | 1 | nan / 0.0 | 0.001 | 0.0 |
| actual / both / Vision only | 69 | 95.7% | 0.051 | 3 | 0 | nan / 1.0 | 0.003 | 0.0 |
| actual / both / Vision + F/T | 69 | 100.0% | 0.028 | 0 | 0 | nan / 0.0 | 0.001 | 0.0 |
| actual / both / F/T only (no pose) | 69 | 81.2% | 0.187 | 1 | 12 | nan / 1.0 | 0.037 | 2.8 |
| actual / holeB / F/T only | 59 | 100.0% | 0.280 | 0 | 0 | nan / nan | 0.003 | 0.0 |
| actual / holeB / Vision only | 59 | 91.5% | 0.087 | 5 | 0 | nan / nan | 0.048 | 10.8 |
| actual / holeB / Vision + F/T | 59 | 100.0% | 0.107 | 0 | 0 | nan / nan | 0.046 | 0.0 |
| actual / holeB / F/T only (no pose) | 59 | 100.0% | 0.250 | 0 | 0 | nan / nan | 0.012 | 0.0 |
