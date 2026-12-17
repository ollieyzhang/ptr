**place_middle_cam, whole task, robustness to grasping-pose changes** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Modality | x 11.5 mm | y 21.2 mm | z_orn 4.85° | z_orn 11.57° | All shifts pooled |
|---|---|---|---|---|---|
| F/T (whole-task output) | 91.5%, 5, 30, 7.0 | 90.1%, 2, 42, 13.0 | 89.8%, 1, 48, 9.0 | 86.2%, 1, 21, 21.0 | 90.0%, 9, 141, 11.0 |
| Vision, 3 cameras | 85.7%, 46, 13, 2.5 | 93.9%, 15, 12, 5.5 | 93.6%, 20, 11, 3.7 | 84.4%, 0, 25, never* | 90.5%, 81, 61, 3.9* |
| Vision, split cameras | 92.3%, 32, 0, 0.0 | 91.9%, 5, 31, 0.0* | 89.8%, 10, 39, 0.0* | 84.4%, 0, 25, never* | 90.5%, 47, 95, 0.0* |
| F/T + Vision (3 cameras) | 95.4%, 3, 16, 0.0 | 94.4%, 3, 22, 8.0 | 96.5%, 2, 15, 5.0 | 84.4%, 0, 25, never* | 94.3%, 8, 78, 4.4* |
