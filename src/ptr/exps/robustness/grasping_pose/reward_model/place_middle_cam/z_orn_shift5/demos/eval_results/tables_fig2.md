**place_middle_cam / z_orn_shift5: input-modality comparison (no relative pose)**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 481 | 89.8% | 0.222 | 1 | 48 | 9.0 / 0.0 | 0.024 | 2.7 |
| Vision (no pose) | 481 | 93.6% | 0.101 | 20 | 11 | 3.7 / 3.0 | 0.012 | 0.5 |
| Vision + F/T (no pose) | 481 | 96.5% | 0.085 | 2 | 15 | 5.0 / 2.0 | 0.008 | 0.3 |
