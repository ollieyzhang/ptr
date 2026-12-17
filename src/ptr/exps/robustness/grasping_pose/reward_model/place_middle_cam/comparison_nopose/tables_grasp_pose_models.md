**place_middle_cam, no-pose reward models, grasping-pose demos: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| x_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| x_shift / Vision (no pose) | 413 | 89.1% | 0.110 | 4 | 41 | 9.0 / 0.0 | 0.029 | 3.4 |
| x_shift / Vision + F/T (no pose) | 413 | 83.8% | 0.146 | 0 | 67 | 12.5 / 0.0 | 0.032 | 3.6 |
| y_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| y_shift / Vision (no pose) | 443 | 50.8% | 0.448 | 141 | 77 | 10.5 / 19.5 (1 onset missed) | 0.039 | 4.2 |
| y_shift / Vision + F/T (no pose) | 443 | 61.4% | 0.382 | 68 | 103 | 24.0 / 0.0 (1 onset missed) | 0.061 | 4.5 |
| z_orn_shift5 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift5 / Vision (no pose) | 481 | 88.8% | 0.117 | 0 | 54 | 11.7 / 0.0 | 0.014 | 1.2 |
| z_orn_shift5 / Vision + F/T (no pose) | 481 | 87.1% | 0.124 | 0 | 62 | 14.3 / 0.0 | 0.014 | 1.5 |
| z_orn_shift12 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift12 / Vision (no pose) | 160 | 77.5% | 0.228 | 0 | 36 | nan / 0.0 (1 onset missed) | 0.006 | 0.0 |
| z_orn_shift12 / Vision + F/T (no pose) | 160 | 77.5% | 0.228 | 0 | 36 | nan / 0.0 (1 onset missed) | 0.001 | 0.0 |

**place_middle_cam, no-pose reward models, grasping-pose demos: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| x_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| x_shift / Vision (no pose) | 413 | 85.0% | 0.209 | 38 | 24 | 0.0 / 4.0 (1 onset missed) | 0.031 | 2.0 |
| x_shift / Vision + F/T (no pose) | 413 | 94.9% | 0.085 | 5 | 16 | 0.0 / 2.0 | 0.010 | 0.6 |
| y_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| y_shift / Vision (no pose) | 443 | 90.1% | 0.157 | 20 | 24 | 9.0 / 2.5 | 0.055 | 4.2 |
| y_shift / Vision + F/T (no pose) | 443 | 93.7% | 0.077 | 3 | 25 | 8.0 / 1.0 | 0.013 | 0.5 |
| z_orn_shift5 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift5 / Vision (no pose) | 481 | 93.8% | 0.105 | 18 | 12 | 4.0 / 5.0 | 0.015 | 1.2 |
| z_orn_shift5 / Vision + F/T (no pose) | 481 | 96.5% | 0.059 | 2 | 15 | 5.0 / 2.0 | 0.005 | 0.2 |
| z_orn_shift12 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift12 / Vision (no pose) | 160 | 84.4% | 0.185 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.005 | 0.0 |
| z_orn_shift12 / Vision + F/T (no pose) | 160 | 84.4% | 0.180 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.002 | 0.0 |

**place_middle_cam, no-pose reward models, grasping-pose demos: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| x_shift / F/T (no pose) | 413 | 91.5% | 0.279 | 5 | 30 | 7.0 / 5.0 | 0.013 | 1.2 |
| x_shift / Vision (no pose) | 413 | 85.7% | 0.131 | 46 | 13 | 2.5 / 4.0 | 0.026 | 3.7 |
| x_shift / Vision + F/T (no pose) | 413 | 95.4% | 0.104 | 3 | 16 | 0.0 / 1.0 | 0.019 | 0.6 |
| y_shift / F/T (no pose) | 443 | 90.1% | 0.258 | 2 | 42 | 13.0 / 1.0 | 0.017 | 1.5 |
| y_shift / Vision (no pose) | 443 | 93.9% | 0.269 | 15 | 12 | 5.5 / 3.0 | 0.044 | 3.4 |
| y_shift / Vision + F/T (no pose) | 443 | 94.4% | 0.219 | 3 | 22 | 8.0 / 1.0 | 0.038 | 0.6 |
| z_orn_shift5 / F/T (no pose) | 481 | 89.8% | 0.222 | 1 | 48 | 9.0 / 0.0 | 0.024 | 2.7 |
| z_orn_shift5 / Vision (no pose) | 481 | 93.6% | 0.101 | 20 | 11 | 3.7 / 3.0 | 0.012 | 0.5 |
| z_orn_shift5 / Vision + F/T (no pose) | 481 | 96.5% | 0.085 | 2 | 15 | 5.0 / 2.0 | 0.008 | 0.3 |
| z_orn_shift12 / F/T (no pose) | 160 | 86.2% | 0.191 | 1 | 21 | 21.0 / 1.0 | 0.003 | 0.0 |
| z_orn_shift12 / Vision (no pose) | 160 | 84.4% | 0.202 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.005 | 0.0 |
| z_orn_shift12 / Vision + F/T (no pose) | 160 | 84.4% | 0.201 | 0 | 25 | nan / 0.0 (1 onset missed) | 0.001 | 0.0 |

**All setups pooled: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 1497 | 76.4% | 0.225 | 145 | 208 | 10.6 / 7.8 (2 onset missed) | 0.025 | 2.6 |
| Vision + F/T (no pose) | 1497 | 77.6% | 0.218 | 68 | 268 | 16.6 / 0.0 (2 onset missed) | 0.031 | 2.8 |

**All setups pooled: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 1497 | 89.2% | 0.157 | 76 | 85 | 5.0 / 2.8 (2 onset missed) | 0.031 | 2.2 |
| Vision + F/T (no pose) | 1497 | 93.9% | 0.084 | 10 | 81 | 4.4 / 1.2 (1 onset missed) | 0.008 | 0.4 |

**All setups pooled: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 1497 | 90.0% | 0.245 | 9 | 141 | 11.0 / 1.6 | 0.017 | 1.7 |
| Vision (no pose) | 1497 | 90.5% | 0.170 | 81 | 61 | 3.9 / 2.6 (1 onset missed) | 0.024 | 2.2 |
| Vision + F/T (no pose) | 1497 | 94.3% | 0.142 | 8 | 78 | 4.4 / 1.0 (1 onset missed) | 0.019 | 0.4 |

