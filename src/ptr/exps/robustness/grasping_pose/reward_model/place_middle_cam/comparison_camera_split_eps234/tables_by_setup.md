**place_middle_cam, hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | unshifted (eval_teleop) | unshifted (eval_teleop2) | x 11.5 mm | y 21.2 mm | z_orn 4.85 deg | z_orn 11.57 deg | no markers | unshifted (both eval sets pooled) | grasp shifts pooled |
|---|---|---|---|---|---|---|---|---|---|
| F/T whole-task output | - | - | - | - | - | - | - | - | - |
| F/T per-hole outputs | 90.3%, 17, 12, 5.5 | 49.4%, 0, 81, never* | 82.1%, 0, 74, 15.0 | - | - | 83.1%, 1, 26, 26.0 | - | 76.0%, 17, 93, 5.5* | 82.4%, 1, 100, 18.7 |
| Vision + F/T, 3 cameras (original) | 88.6%, 9, 25, 12.5 | 49.4%, 0, 81, never* | 83.8%, 0, 67, 12.5 | - | - | 77.5%, 0, 36, never* | - | 74.9%, 9, 106, 12.5* | 82.0%, 0, 103, 12.5* |
| Fused whole task: mean(F/T whole-task, mean of split-vision holes) | - | - | - | - | - | - | - | - | - |
| Fused: mean(per-hole F/T, split vision) | 93.0%, 0, 21, 9.5 | 49.4%, 0, 81, never* | 72.2%, 0, 115, 21.5 | - | - | 81.9%, 0, 29, 25.0 | - | 77.8%, 0, 102, 9.5* | 74.9%, 0, 144, 22.7 |
| Vision trigger, F/T veto (floor 0.1) | 93.3%, 0, 20, 9.0 | 49.4%, 0, 81, never* | 72.6%, 0, 113, 23.0 | - | - | 86.9%, 0, 21, 11.0 | - | 78.0%, 0, 101, 9.0* | 76.6%, 0, 134, 19.0 |
| Vision trigger, F/T veto (floor 0.3) | 93.3%, 0, 20, 9.0 | 49.4%, 0, 81, never* | 72.4%, 0, 114, 23.0 | - | - | 85.0%, 0, 24, 11.0 | - | 78.0%, 0, 101, 9.0* | 75.9%, 0, 138, 19.0 |
| Vision trigger, F/T veto (floor 0.5) | 93.3%, 0, 20, 9.0 | 49.4%, 0, 81, never* | 71.9%, 0, 116, 23.0 | - | - | 83.8%, 0, 26, 11.0 | - | 78.0%, 0, 101, 9.0* | 75.2%, 0, 142, 19.0 |
| Vision, 3 cameras | 88.0%, 4, 32, 36.5 | 98.1%, 0, 3, 2.0 | 89.1%, 4, 41, 9.0 | - | - | 77.5%, 0, 36, never* | - | 91.5%, 4, 35, 25.0 | 85.9%, 4, 77, 9.0* |
| Split: A left wrist, B head | 93.3%, 0, 20, 9.0 | 99.4%, 0, 1, 1.0 | 72.6%, 0, 113, 23.0 | - | - | 91.9%, 0, 13, 9.0 | - | 95.4%, 0, 21, 6.3 | 78.0%, 0, 126, 18.3 |
| Split: A left wrist, B right wrist | 93.3%, 0, 20, 9.0 | 99.4%, 0, 1, 1.0 | 72.6%, 0, 113, 23.0 | - | - | 91.9%, 0, 13, 9.0 | - | 95.4%, 0, 21, 6.3 | 78.0%, 0, 126, 18.3 |
| Split: A left wrist, B head + right wrist | 93.3%, 0, 20, 9.0 | 99.4%, 0, 1, 1.0 | 72.6%, 0, 113, 23.0 | - | - | 91.9%, 0, 13, 9.0 | - | 95.4%, 0, 21, 6.3 | 78.0%, 0, 126, 18.3 |

**place_middle_cam, hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | unshifted (eval_teleop) | unshifted (eval_teleop2) | x 11.5 mm | y 21.2 mm | z_orn 4.85 deg | z_orn 11.57 deg | no markers | unshifted (both eval sets pooled) | grasp shifts pooled |
|---|---|---|---|---|---|---|---|---|---|
| F/T whole-task output | - | - | - | - | - | - | - | - | - |
| F/T per-hole outputs | 94.0%, 10, 8, 8.0 | 1.2%, 0, 158, never* | 94.4%, 5, 18, 0.5 | - | - | 86.2%, 2, 20, 20.0 | - | 61.7%, 10, 166, 8.0* | 92.1%, 7, 38, 7.0 |
| Vision + F/T, 3 cameras (original) | 98.0%, 1, 5, 5.0 | 1.2%, 0, 158, never* | 94.9%, 5, 16, 0.0 | - | - | 84.4%, 0, 25, never* | - | 64.3%, 1, 163, 5.0* | 92.0%, 5, 41, 0.0* |
| Fused whole task: mean(F/T whole-task, mean of split-vision holes) | - | - | - | - | - | - | - | - | - |
| Fused: mean(per-hole F/T, split vision) | 97.0%, 1, 8, 8.0 | 1.2%, 0, 158, never* | 94.9%, 7, 14, 0.0 | - | - | 84.4%, 0, 25, never* | - | 63.6%, 1, 166, 8.0* | 92.0%, 7, 39, 0.0* |
| Vision trigger, F/T veto (floor 0.1) | 97.3%, 1, 7, 7.0 | 1.2%, 0, 158, never* | 95.2%, 11, 9, 0.0 | - | - | 84.4%, 0, 25, never* | - | 63.8%, 1, 165, 7.0* | 92.1%, 11, 34, 0.0* |
| Vision trigger, F/T veto (floor 0.3) | 97.3%, 1, 7, 7.0 | 1.2%, 0, 158, never* | 95.4%, 8, 11, 0.0 | - | - | 84.4%, 0, 25, never* | - | 63.8%, 1, 165, 7.0* | 92.3%, 8, 36, 0.0* |
| Vision trigger, F/T veto (floor 0.5) | 97.3%, 1, 7, 7.0 | 1.2%, 0, 158, never* | 95.4%, 7, 12, 0.0 | - | - | 84.4%, 0, 25, never* | - | 63.8%, 1, 165, 7.0* | 92.3%, 7, 37, 0.0* |
| Vision, 3 cameras | 94.6%, 16, 0, 0.0 | 70.6%, 0, 47, 0.0 | 85.0%, 38, 24, 0.0* | - | - | 84.4%, 0, 25, never* | - | 86.3%, 16, 47, 0.0 | 84.8%, 38, 49, 0.0* |
| Split: A left wrist, B head | 92.3%, 15, 8, 8.0 | 49.4%, 1, 80, 1.0 | 94.2%, 24, 0, 0.0 | - | - | 84.4%, 0, 25, never* | - | 77.3%, 16, 88, 4.5 | 91.4%, 24, 25, 0.0* |
| Split: A left wrist, B right wrist | 94.6%, 0, 16, never* | 1.2%, 0, 158, never* | 78.2%, 34, 56, 65.0* | - | - | 84.4%, 0, 25, never* | - | 62.1%, 0, 174, never* | 79.9%, 34, 81, 65.0* |
| Split: A left wrist, B head + right wrist | 93.0%, 16, 5, 5.0 | 45.6%, 2, 85, 0.0 | 84.7%, 63, 0, 0.0 | - | - | 84.4%, 0, 25, never* | - | 76.5%, 18, 90, 2.5 | 84.6%, 63, 25, 0.0* |

**place_middle_cam, whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | unshifted (eval_teleop) | unshifted (eval_teleop2) | x 11.5 mm | y 21.2 mm | z_orn 4.85 deg | z_orn 11.57 deg | no markers | unshifted (both eval sets pooled) | grasp shifts pooled |
|---|---|---|---|---|---|---|---|---|---|
| F/T whole-task output | 92.3%, 10, 13, 13.0 | 49.4%, 0, 81, never* | 91.5%, 5, 30, 7.0 | - | - | 86.2%, 1, 21, 21.0 | - | 77.3%, 10, 94, 13.0* | 90.1%, 6, 51, 11.7 |
| F/T per-hole outputs | 94.3%, 9, 8, 8.0 | 49.4%, 0, 81, never* | 95.2%, 6, 14, 0.0 | - | - | 87.5%, 1, 19, 19.0 | - | 78.6%, 9, 89, 8.0* | 93.0%, 7, 33, 6.3 |
| Vision + F/T, 3 cameras (original) | 98.3%, 1, 4, 2.0 | 49.4%, 0, 81, never* | 95.4%, 3, 16, 0.0 | - | - | 84.4%, 0, 25, never* | - | 81.3%, 1, 85, 2.0* | 92.3%, 3, 41, 0.0* |
| Fused whole task: mean(F/T whole-task, mean of split-vision holes) | 95.3%, 1, 13, 13.0 | 49.4%, 0, 81, never* | 92.3%, 5, 27, 6.0 | - | - | 84.4%, 0, 25, never* | - | 79.3%, 1, 94, 13.0* | 90.1%, 5, 52, 6.0* |
| Fused: mean(per-hole F/T, split vision) | 97.3%, 1, 7, 7.0 | 49.4%, 0, 81, never* | 95.6%, 7, 11, 0.0 | - | - | 84.4%, 0, 25, never* | - | 80.6%, 1, 88, 7.0* | 92.5%, 7, 36, 0.0* |
| Vision trigger, F/T veto (floor 0.1) | 97.7%, 0, 7, 7.0 | 49.4%, 0, 81, never* | 95.6%, 9, 9, 0.0 | - | - | 84.4%, 0, 25, never* | - | 80.8%, 0, 88, 7.0* | 92.5%, 9, 34, 0.0* |
| Vision trigger, F/T veto (floor 0.3) | 97.7%, 0, 7, 7.0 | 49.4%, 0, 81, never* | 95.6%, 7, 11, 0.0 | - | - | 84.4%, 0, 25, never* | - | 80.8%, 0, 88, 7.0* | 92.5%, 7, 36, 0.0* |
| Vision trigger, F/T veto (floor 0.5) | 97.7%, 0, 7, 7.0 | 49.4%, 0, 81, never* | 95.4%, 7, 12, 0.0 | - | - | 84.4%, 0, 25, never* | - | 80.8%, 0, 88, 7.0* | 92.3%, 7, 37, 0.0* |
| Vision, 3 cameras | 98.3%, 5, 0, 0.0 | 100.0%, 0, 0, 0.0 | 85.7%, 46, 13, 2.5 | - | - | 84.4%, 0, 25, never* | - | 98.9%, 5, 0, 0.0 | 85.3%, 46, 38, 2.5* |
| Split: A left wrist, B head | 97.3%, 0, 8, 8.0 | 98.8%, 0, 2, 1.0 | 96.4%, 15, 0, 0.0 | - | - | 84.4%, 0, 25, never* | - | 97.8%, 0, 10, 4.5 | 93.0%, 15, 25, 0.0* |
| Split: A left wrist, B right wrist | 94.6%, 0, 16, never* | 49.4%, 0, 81, never* | 82.1%, 18, 56, never* | - | - | 84.4%, 0, 25, never* | - | 78.9%, 0, 97, never* | 82.7%, 18, 81, never* |
| Split: A left wrist, B head + right wrist | 98.7%, 0, 4, 4.0 | 98.8%, 0, 2, 1.0 | 92.3%, 32, 0, 0.0 | - | - | 84.4%, 0, 25, never* | - | 98.7%, 0, 6, 2.5 | 90.1%, 32, 25, 0.0* |

