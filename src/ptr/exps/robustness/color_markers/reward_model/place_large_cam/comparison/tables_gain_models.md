**place_large_cam: reward models per gain setup (all clips of the setup)**
| Setup / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| nocolor / F/T only | 324 | 93.2% | 0.203 | 17 | 5 | 1.5 / 5.0 | 0.012 | 0.9 |
| nocolor / Vision only | 324 | 93.2% | 0.151 | 12 | 10 | 4.0 / 2.5 | 0.072 | 4.2 |
| nocolor / Vision + F/T | 324 | 96.6% | 0.117 | 7 | 4 | 1.5 / 3.0 | 0.015 | 0.0 |
