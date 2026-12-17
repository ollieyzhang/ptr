**place_middle_cam, no-pose reward models: hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | x (11.5 mm) | y (21.2 mm) | z_orn 4.85 deg | z_orn 11.57 deg |
|---|---|---|---|---|
| F/T (no pose) | - | - | - | - |
| Vision (no pose) | 89.1%, 4, 41, 9.0 | 50.8%, 141, 77, 10.5* | 88.8%, 0, 54, 11.7 | 77.5%, 0, 36, never* |
| Vision + F/T (no pose) | 83.8%, 0, 67, 12.5 | 61.4%, 68, 103, 24.0* | 87.1%, 0, 62, 14.3 | 77.5%, 0, 36, never* |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

**place_middle_cam, no-pose reward models: hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | x (11.5 mm) | y (21.2 mm) | z_orn 4.85 deg | z_orn 11.57 deg |
|---|---|---|---|---|
| F/T (no pose) | - | - | - | - |
| Vision (no pose) | 85.0%, 38, 24, 0.0* | 90.1%, 20, 24, 9.0 | 93.8%, 18, 12, 4.0 | 84.4%, 0, 25, never* |
| Vision + F/T (no pose) | 94.9%, 5, 16, 0.0 | 93.7%, 3, 25, 8.0 | 96.5%, 2, 15, 5.0 | 84.4%, 0, 25, never* |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

**place_middle_cam, no-pose reward models: whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames)
| Modality | x (11.5 mm) | y (21.2 mm) | z_orn 4.85 deg | z_orn 11.57 deg |
|---|---|---|---|---|
| F/T (no pose) | 91.5%, 5, 30, 7.0 | 90.1%, 2, 42, 13.0 | 89.8%, 1, 48, 9.0 | 86.2%, 1, 21, 21.0 |
| Vision (no pose) | 85.7%, 46, 13, 2.5 | 93.9%, 15, 12, 5.5 | 93.6%, 20, 11, 3.7 | 84.4%, 0, 25, never* |
| Vision + F/T (no pose) | 95.4%, 3, 16, 0.0 | 94.4%, 3, 22, 8.0 | 96.5%, 2, 15, 5.0 | 84.4%, 0, 25, never* |

(lag = mean frames from the label turning positive to the model reaching P>=0.85; never = success never detected; * = some onsets were never detected, the mean is over the detected ones)

