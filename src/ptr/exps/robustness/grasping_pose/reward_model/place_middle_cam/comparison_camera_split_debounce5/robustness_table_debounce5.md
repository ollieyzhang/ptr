**place_middle_cam, whole task, robustness to grasping-pose changes (5-frame rule)** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Modality | x 11.5 mm | y 21.2 mm | z_orn 4.85° | z_orn 11.57° | All shifts pooled |
|---|---|---|---|---|---|
| F/T (whole-task output) | 88.1%, 4, 45, 13.5 | 88.3%, 2, 50, 20.0* | 85.0%, 0, 72, 18.5* | 83.8%, 1, 25, 25.0 | 86.7%, 7, 192, 18.2* |
| Vision, 3 cameras | 85.7%, 35, 24, 0.0* | 93.9%, 6, 21, 8.0 | 92.7%, 16, 19, 6.3 | 84.4%, 0, 25, never* | 90.2%, 57, 89, 5.8* |
| Vision, split cameras | 96.4%, 14, 1, 0.5 | 91.2%, 3, 36, 6.0* | 89.2%, 5, 47, 5.0* | 84.4%, 0, 25, never* | 91.2%, 22, 109, 3.4* |
| F/T + Vision (3 cameras) | 93.5%, 1, 26, 3.0 | 91.9%, 1, 35, 13.0 | 94.0%, 2, 27, 9.0 | 84.4%, 0, 25, never* | 92.2%, 4, 113, 8.4* |
