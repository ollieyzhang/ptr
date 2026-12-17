**place_middle_cam / z_orn_shift12: input-modality comparison (no relative pose)**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 160 | 86.2% | 0.191 | 1 | 21 | 21.0 / 1.0 | 0.003 | 0.0 |
| Vision (no pose) | 160 | 84.4% | 0.202 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.005 | 0.0 |
| Vision + F/T (no pose) | 160 | 84.4% | 0.201 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.001 | 0.0 |
