**place_middle_cam / x_shift: input-modality comparison (no relative pose)**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 413 | 91.5% | 0.279 | 5 | 30 | 7.0 / 5.0 | 0.013 | 1.2 |
| Vision (no pose) | 413 | 85.7% | 0.131 | 46 | 13 | 2.5 / 4.0 | 0.026 | 3.7 |
| Vision + F/T (no pose) | 413 | 95.4% | 0.104 | 3 | 16 | 0.0 / 1.0 | 0.019 | 0.6 |
