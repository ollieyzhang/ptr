Large-object models retrained on training2 + training2.1 (14 episodes), no relative pose, seed 42, scored with `grasping_pose/reward_model/place_large_cam/score_camera_split.py --runs-set training2.1` (raw: `comparison_camera_split_training2.1/`). Unshifted = moving episodes 000-001 of `evaluation_teleop_training2`. One training run per model; 1-2 episodes per condition.

**place_large_cam, robustness to grasping-pose shifts, whole task** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted | y 25.5 mm | xy 33.1 mm | z_orn 7.34 deg | z_orn 10.23 deg | All shifts pooled |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 85.2%, 22, 43, 6.0 | 96.3%, 1, 14, 5.0 | 96.4%, 6, 7, 0.5 | 92.4%, 9, 17, 6.5 | 85.1%, 7, 32, 4.5 | 93.2%, 23, 70, 4.1 |
| Vision, split (A: left wrist, B: head) | 97.9%, 0, 9, 4.0 | 92.9%, 20, 9, 3.5 | 84.5%, 5, 51, 2.0 | 92.2%, 0, 27, 10.5 | 92.7%, 1, 18, 7.5 | 90.5%, 26, 105, 5.9 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 97.5%, 0, 11, 4.0 | 96.6%, 1, 13, 3.5 | 85.6%, 1, 51, 0.0* | 91.9%, 0, 28, 8.5 | 93.1%, 3, 15, 6.0 | 91.9%, 5, 107, 5.1* |

**place_large_cam, robustness to grasping-pose shifts, hole A** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted | y 25.5 mm | xy 33.1 mm | z_orn 7.34 deg | z_orn 10.23 deg | All shifts pooled |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 82.0%, 14, 65, 3.0 | 95.6%, 6, 12, 3.0 | 89.0%, 0, 40, 16.5 | 95.1%, 5, 12, 6.0 | 84.0%, 4, 38, 7.0 | 91.5%, 15, 102, 7.6 |
| Vision, split (A: left wrist, B: head) | 98.6%, 0, 6, 2.5 | 94.9%, 3, 18, 2.3 | 95.3%, 6, 11, 1.0 | 95.1%, 0, 17, 7.5 | 90.5%, 1, 24, 8.0 | 94.2%, 10, 70, 4.4 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 98.2%, 0, 8, 2.5 | 96.8%, 3, 10, 1.0 | 97.2%, 1, 9, 1.0 | 94.2%, 0, 20, 9.5 | 92.0%, 2, 19, 7.5 | 95.3%, 6, 58, 4.3 |

**place_large_cam, robustness to grasping-pose shifts, hole B** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted | y 25.5 mm | xy 33.1 mm | z_orn 7.34 deg | z_orn 10.23 deg | All shifts pooled |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 94.3%, 7, 18, 4.0 | 94.1%, 4, 20, 3.5 | 96.7%, 4, 8, 0.5 | 90.4%, 2, 31, 7.0 | 80.9%, 4, 46, 8.0 | 91.4%, 14, 105, 4.8 |
| Vision, split (A: left wrist, B: head) | 90.4%, 1, 41, 5.0 | 81.9%, 21, 53, 11.0 | 72.1%, 0, 101, 7.0 | 80.5%, 0, 67, 18.5 | 80.5%, 26, 25, 11.5 | 78.7%, 47, 246, 12.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 96.6%, 1, 14, 5.0 | 87.7%, 2, 48, 3.5 | 72.1%, 0, 101, 0.0* | 79.7%, 0, 70, 14.5 | 74.4%, 0, 67, 18.5 | 79.1%, 2, 286, 10.4* |

