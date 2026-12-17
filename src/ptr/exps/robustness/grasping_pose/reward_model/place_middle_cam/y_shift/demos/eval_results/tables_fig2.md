**place_middle_cam / y_shift: input-modality comparison (no relative pose)**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 443 | 90.1% | 0.258 | 2 | 42 | 13.0 / 1.0 | 0.017 | 1.5 |
| Vision (no pose) | 443 | 93.9% | 0.269 | 15 | 12 | 5.5 / 3.0 | 0.044 | 3.4 |
| Vision + F/T (no pose) | 443 | 94.4% | 0.219 | 3 | 22 | 8.0 / 1.0 | 0.038 | 0.6 |
