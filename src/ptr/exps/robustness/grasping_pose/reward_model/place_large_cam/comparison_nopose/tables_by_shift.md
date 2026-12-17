**place_large_cam, no-pose reward models: hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | y (25.5 mm) | xy (33.1 mm) | z_orn 7.34 deg | z_orn 10.23 deg |
|---|---|---|---|---|
| F/T (no pose) | - | - | - | - |
| Vision (no pose) | 87.5%, 0, 51, 3.7 | 80.9%, 0, 69, 29.0* | 95.6%, 13, 2, 1.0 | 88.9%, 1, 28, 12.5 |
| Vision + F/T (no pose) | 82.6%, 0, 71, 12.0 | 75.1%, 0, 90, never* | 98.0%, 3, 4, 2.0 | 88.2%, 0, 31, 13.5 |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

**place_large_cam, no-pose reward models: hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | y (25.5 mm) | xy (33.1 mm) | z_orn 7.34 deg | z_orn 10.23 deg |
|---|---|---|---|---|
| F/T (no pose) | - | - | - | - |
| Vision (no pose) | 74.0%, 0, 106, 18.5 | 71.3%, 0, 104, 50.0* | 85.2%, 0, 51, 7.0 | 64.5%, 0, 93, 25.5 |
| Vision + F/T (no pose) | 70.6%, 0, 120, never* | 71.0%, 0, 105, never* | 78.2%, 0, 75, 9.5 | 59.5%, 0, 106, 26.5 |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

**place_large_cam, no-pose reward models: whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | y (25.5 mm) | xy (33.1 mm) | z_orn 7.34 deg | z_orn 10.23 deg |
|---|---|---|---|---|
| F/T (no pose) | 95.3%, 13, 6, 3.0 | 91.4%, 30, 1, 0.5 | 89.2%, 13, 24, 11.5 | 79.4%, 5, 49, 0.0* |
| Vision (no pose) | 88.7%, 0, 46, 10.5 | 84.5%, 0, 56, never* | 95.9%, 12, 2, 1.0 | 91.2%, 1, 22, 9.5 |
| Vision + F/T (no pose) | 86.3%, 0, 56, never* | 84.5%, 0, 56, never* | 95.9%, 3, 11, 3.5 | 88.2%, 0, 31, 12.0 |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

