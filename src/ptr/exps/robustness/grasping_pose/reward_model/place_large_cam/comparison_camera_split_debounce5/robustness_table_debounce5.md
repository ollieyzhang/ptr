**place_large_cam, whole task, robustness to grasping-pose changes (5-frame rule)** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Modality | y 25.5 mm | xy 33.1 mm | z_orn 7.34° | z_orn 10.23° | All shifts pooled |
|---|---|---|---|---|---|
| F/T (whole-task output) | 96.3%, 5, 10, 5.0 | 91.7%, 25, 5, 2.5 | 88.4%, 7, 33, 16.5 | 80.2%, 1, 51, 0.0* | 90.0%, 38, 99, 6.9* |
| Vision, 3 cameras | 86.3%, 0, 56, never* | 84.5%, 0, 56, never* | 93.6%, 12, 10, 5.0 | 88.2%, 1, 30, 13.5 | 88.0%, 13, 152, 9.2* |
| Vision, split cameras | 91.2%, 0, 36, 8.0* | 94.5%, 2, 18, 6.5 | 91.9%, 5, 23, 11.5 | 89.7%, 5, 22, 11.0 | 91.9%, 12, 99, 9.4* |
| F/T + Vision (3 cameras) | 86.3%, 0, 56, never* | 84.5%, 0, 56, never* | 90.7%, 3, 29, 7.5 | 81.3%, 0, 49, 16.0 | 86.0%, 3, 190, 11.8* |
