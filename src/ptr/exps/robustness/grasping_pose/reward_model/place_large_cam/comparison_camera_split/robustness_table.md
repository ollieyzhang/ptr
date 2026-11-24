**place_large_cam, whole task, robustness to grasping-pose changes** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Modality | y 25.5 mm | xy 33.1 mm | z_orn 7.34° | z_orn 10.23° | All shifts pooled |
|---|---|---|---|---|---|
| F/T (whole-task output) | 95.3%, 13, 6, 3.0 | 91.4%, 30, 1, 0.5 | 89.2%, 13, 24, 11.5 | 79.4%, 5, 49, 0.0* | 89.8%, 61, 80, 4.3* |
| Vision, 3 cameras | 88.7%, 0, 46, 10.5 | 84.5%, 0, 56, never* | 95.9%, 12, 2, 1.0 | 91.2%, 1, 22, 9.5 | 89.9%, 13, 126, 7.0* |
| Vision, split cameras | 92.4%, 1, 30, 12.5 | 96.4%, 6, 7, 1.5 | 94.2%, 5, 15, 7.5 | 92.7%, 5, 14, 7.0 | 94.0%, 17, 66, 7.1 |
| F/T + Vision (3 cameras) | 86.3%, 0, 56, never* | 84.5%, 0, 56, never* | 95.9%, 3, 11, 3.5 | 88.2%, 0, 31, 12.0 | 88.6%, 3, 154, 7.8* |
