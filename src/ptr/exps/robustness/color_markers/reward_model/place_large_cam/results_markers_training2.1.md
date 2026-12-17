Large-object models retrained on training2 + training2.1 (14 episodes), no relative pose, seed 42, scored with `grasping_pose/reward_model/place_large_cam/score_camera_split.py --runs-set training2.1` (raw: `comparison_camera_split_training2.1/`). Unshifted = moving episodes 000-001 of `evaluation_teleop_training2`. One training run per model; 1-2 episodes per condition.

**place_large_cam, robustness to color markers, whole task** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted (markers) | no markers |
|---|---|---|
| F/T (per-hole outputs) | 85.2%, 22, 43, 6.0 | 77.5%, 73, 0, 0.0 |
| Vision, split (A: left wrist, B: head) | 97.9%, 0, 9, 4.0 | 91.7%, 2, 25, 4.5 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 97.5%, 0, 11, 4.0 | 90.1%, 1, 31, 7.5 |

**place_large_cam, robustness to color markers, hole A** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted (markers) | no markers |
|---|---|---|
| F/T (per-hole outputs) | 82.0%, 14, 65, 3.0 | 76.9%, 75, 0, 0.0 |
| Vision, split (A: left wrist, B: head) | 98.6%, 0, 6, 2.5 | 84.9%, 2, 47, 20.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 98.2%, 0, 8, 2.5 | 95.4%, 4, 11, 0.0 |

**place_large_cam, robustness to color markers, hole B** (cell: accuracy, FP frames, FN frames, onset lag in frames; never = success never detected, * = some onsets missed)
| Model | unshifted (markers) | no markers |
|---|---|---|
| F/T (per-hole outputs) | 94.3%, 7, 18, 4.0 | 91.4%, 3, 25, 3.0 |
| Vision, split (A: left wrist, B: head) | 90.4%, 1, 41, 5.0 | 87.0%, 2, 40, 1.5 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 96.6%, 1, 14, 5.0 | 48.5%, 0, 167, 17.5 |

