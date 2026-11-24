**place_large_cam, no-pose reward models, grasping-pose demos: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| y_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| y_shift / Vision (no pose) | 408 | 87.5% | 0.111 | 0 | 51 | 3.7 / 0.0 | 0.042 | 5.1 |
| y_shift / Vision + F/T (no pose) | 408 | 82.6% | 0.166 | 0 | 71 | 12.0 / 0.0 | 0.029 | 2.4 |
| xy_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| xy_shift / Vision (no pose) | 362 | 80.9% | 0.181 | 0 | 69 | 29.0 / 0.0 (1 onset missed) | 0.026 | 1.6 |
| xy_shift / Vision + F/T (no pose) | 362 | 75.1% | 0.254 | 0 | 90 | nan / 0.0 (2 onset missed) | 0.001 | 0.0 |
| z_orn_shift5 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift5 / Vision (no pose) | 344 | 95.6% | 0.064 | 13 | 2 | 1.0 / 6.0 | 0.006 | 0.4 |
| z_orn_shift5 / Vision + F/T (no pose) | 344 | 98.0% | 0.050 | 3 | 4 | 2.0 / 1.5 | 0.004 | 0.0 |
| z_orn_shift12 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift12 / Vision (no pose) | 262 | 88.9% | 0.115 | 1 | 28 | 12.5 / 0.5 | 0.014 | 0.5 |
| z_orn_shift12 / Vision + F/T (no pose) | 262 | 88.2% | 0.124 | 0 | 31 | 13.5 / 0.0 | 0.010 | 1.5 |

**place_large_cam, no-pose reward models, grasping-pose demos: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| y_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| y_shift / Vision (no pose) | 408 | 74.0% | 0.227 | 0 | 106 | 18.5 / 0.0 | 0.047 | 4.0 |
| y_shift / Vision + F/T (no pose) | 408 | 70.6% | 0.286 | 0 | 120 | nan / 0.0 (2 onset missed) | 0.018 | 0.0 |
| xy_shift / F/T (no pose) | - | - | - | - | - | - | - | - |
| xy_shift / Vision (no pose) | 362 | 71.3% | 0.280 | 0 | 104 | 50.0 / 0.0 (1 onset missed) | 0.017 | 0.7 |
| xy_shift / Vision + F/T (no pose) | 362 | 71.0% | 0.297 | 0 | 105 | nan / 0.0 (2 onset missed) | 0.000 | 0.0 |
| z_orn_shift5 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift5 / Vision (no pose) | 344 | 85.2% | 0.156 | 0 | 51 | 7.0 / 0.0 | 0.015 | 1.1 |
| z_orn_shift5 / Vision + F/T (no pose) | 344 | 78.2% | 0.194 | 0 | 75 | 9.5 / 0.0 | 0.033 | 6.1 |
| z_orn_shift12 / F/T (no pose) | - | - | - | - | - | - | - | - |
| z_orn_shift12 / Vision (no pose) | 262 | 64.5% | 0.340 | 0 | 93 | 25.5 / 0.0 | 0.044 | 4.1 |
| z_orn_shift12 / Vision + F/T (no pose) | 262 | 59.5% | 0.376 | 0 | 106 | 26.5 / 0.0 | 0.052 | 9.2 |

**place_large_cam, no-pose reward models, grasping-pose demos: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| y_shift / F/T (no pose) | 408 | 95.3% | 0.157 | 13 | 6 | 3.0 / 2.0 | 0.018 | 1.0 |
| y_shift / Vision (no pose) | 408 | 88.7% | 0.159 | 0 | 46 | 10.5 / 0.0 | 0.037 | 3.9 |
| y_shift / Vision + F/T (no pose) | 408 | 86.3% | 0.221 | 0 | 56 | nan / 0.0 (2 onset missed) | 0.021 | 0.0 |
| xy_shift / F/T (no pose) | 362 | 91.4% | 0.142 | 30 | 1 | 0.5 / 2.0 | 0.009 | 0.7 |
| xy_shift / Vision (no pose) | 362 | 84.5% | 0.227 | 0 | 56 | nan / 0.0 (2 onset missed) | 0.012 | 0.0 |
| xy_shift / Vision + F/T (no pose) | 362 | 84.5% | 0.272 | 0 | 56 | nan / 0.0 (2 onset missed) | 0.000 | 0.0 |
| z_orn_shift5 / F/T (no pose) | 344 | 89.2% | 0.177 | 13 | 24 | 11.5 / 3.5 | 0.024 | 2.1 |
| z_orn_shift5 / Vision (no pose) | 344 | 95.9% | 0.097 | 12 | 2 | 1.0 / 6.0 | 0.010 | 0.4 |
| z_orn_shift5 / Vision + F/T (no pose) | 344 | 95.9% | 0.112 | 3 | 11 | 3.5 / 1.5 | 0.012 | 2.5 |
| z_orn_shift12 / F/T (no pose) | 262 | 79.4% | 0.363 | 5 | 49 | 0.0 / 0.0 (1 onset missed) | 0.054 | 1.9 |
| z_orn_shift12 / Vision (no pose) | 262 | 91.2% | 0.222 | 1 | 22 | 9.5 / 0.5 | 0.027 | 0.6 |
| z_orn_shift12 / Vision + F/T (no pose) | 262 | 88.2% | 0.245 | 0 | 31 | 12.0 / 0.0 | 0.026 | 4.5 |

**All setups pooled: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 1376 | 88.1% | 0.119 | 14 | 150 | 8.4 / 1.9 (1 onset missed) | 0.024 | 2.2 |
| Vision + F/T (no pose) | 1376 | 85.5% | 0.152 | 3 | 196 | 9.6 / 0.4 (2 onset missed) | 0.012 | 1.0 |

**All setups pooled: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 1376 | 74.3% | 0.245 | 0 | 354 | 21.7 / 0.0 (1 onset missed) | 0.030 | 2.4 |
| Vision + F/T (no pose) | 1376 | 70.5% | 0.283 | 0 | 406 | 18.0 / 0.0 (4 onset missed) | 0.023 | 3.1 |

**All setups pooled: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 1376 | 89.8% | 0.197 | 61 | 80 | 4.3 / 1.8 (1 onset missed) | 0.023 | 1.3 |
| Vision (no pose) | 1376 | 89.9% | 0.173 | 13 | 126 | 7.0 / 2.2 (2 onset missed) | 0.022 | 1.4 |
| Vision + F/T (no pose) | 1376 | 88.6% | 0.212 | 3 | 154 | 7.8 / 0.5 (4 onset missed) | 0.014 | 1.3 |

