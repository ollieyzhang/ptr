**place_large_cam, no-pose reward models, grasping-pose demos: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| unshifted / F/T (no pose) | - | - | - | - | - | - | - | - |
| unshifted / Vision (no pose) | 551 | 91.3% | 0.130 | 44 | 4 | 1.0 / 1.0 | 0.038 | 5.2 |
| unshifted / Vision + F/T (no pose) | 551 | 98.4% | 0.041 | 8 | 1 | 0.5 / 0.5 | 0.017 | 2.2 |

**place_large_cam, no-pose reward models, grasping-pose demos: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| unshifted / F/T (no pose) | - | - | - | - | - | - | - | - |
| unshifted / Vision (no pose) | 551 | 96.0% | 0.051 | 4 | 18 | 2.5 / 0.0 | 0.013 | 0.9 |
| unshifted / Vision + F/T (no pose) | 551 | 94.7% | 0.054 | 3 | 26 | 2.5 / 0.5 | 0.023 | 3.7 |

**place_large_cam, no-pose reward models, grasping-pose demos: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| unshifted / F/T (no pose) | 551 | 84.2% | 0.170 | 67 | 20 | 4.0 / 0.5 | 0.014 | 1.9 |
| unshifted / Vision (no pose) | 551 | 89.7% | 0.086 | 52 | 5 | 2.0 / 1.0 | 0.025 | 5.4 |
| unshifted / Vision + F/T (no pose) | 551 | 97.3% | 0.045 | 10 | 5 | 2.5 / 0.5 | 0.019 | 1.4 |

**All setups pooled: hole A**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 551 | 91.3% | 0.130 | 44 | 4 | 1.0 / 1.0 | 0.038 | 5.2 |
| Vision + F/T (no pose) | 551 | 98.4% | 0.041 | 8 | 1 | 0.5 / 0.5 | 0.017 | 2.2 |

**All setups pooled: hole B**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | - | - | - | - | - | - | - | - |
| Vision (no pose) | 551 | 96.0% | 0.051 | 4 | 18 | 2.5 / 0.0 | 0.013 | 0.9 |
| Vision + F/T (no pose) | 551 | 94.7% | 0.054 | 3 | 26 | 2.5 / 0.5 | 0.023 | 3.7 |

**All setups pooled: whole task**
| Setup / scope / model | Frames | Accuracy @0.85 | MAE vs GT | FP frames | FN frames | Lag onset / offset | Noise (abs diff) | Flips per 100 steady |
|---|---|---|---|---|---|---|---|---|
| F/T (no pose) | 551 | 84.2% | 0.170 | 67 | 20 | 4.0 / 0.5 | 0.014 | 1.9 |
| Vision (no pose) | 551 | 89.7% | 0.086 | 52 | 5 | 2.0 / 1.0 | 0.025 | 5.4 |
| Vision + F/T (no pose) | 551 | 97.3% | 0.045 | 10 | 5 | 2.5 / 0.5 | 0.019 | 1.4 |

