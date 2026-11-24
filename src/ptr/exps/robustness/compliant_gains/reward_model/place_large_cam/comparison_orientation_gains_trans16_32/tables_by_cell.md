demo: rot wrench 4, pose/vel 4/8 (training demos)  (2 episodes)
wrench2: rot wrench 2, pose/vel 4/8  (2 episodes)
pose16: rot wrench 4, pose/vel 16/16  (2 episodes)
wrench2pose16: rot wrench 2, pose/vel 16/16 (robot default)  (2 episodes)
trans4_8: trans pose/vel 4/8 (zeta 2), rotation = demo gains  (2 episodes)
trans4_16: trans pose/vel 4/16 (zeta 4), rotation = demo gains  (2 episodes)
trans16_32: trans pose/vel 16/32 (zeta 4), rotation = demo gains  (2 episodes)

**place_large_cam orientation gains, hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 82.5%, 0, 77, 2.0* | 64.7%, 3, 131, 80.0 | 85.0%, 15, 36, 7.0 | 74.4%, 0, 113, 18.8 | 77.9%, 8, 71, 2.0 | 62.2%, 15, 96, 13.5 | 77.3%, 0, 70, 3.0 |
| Vision, split (A: left wrist, B: head) | 98.9%, 1, 4, 2.0 | 87.6%, 0, 47, 13.0 | 94.7%, 3, 15, 2.3 | 94.3%, 0, 25, 5.5 | 96.6%, 8, 4, 4.0 | 93.5%, 0, 19, 4.5 | 97.1%, 3, 6, 2.5 |
| Vision + F/T, 3 cameras | 97.9%, 8, 1, 0.5 | 87.4%, 1, 47, 14.2 | 98.5%, 1, 4, 0.3 | 94.1%, 1, 25, 5.8 | 96.1%, 9, 5, 3.0 | 96.6%, 4, 6, 1.0 | 94.2%, 15, 3, 1.5 |

**place_large_cam orientation gains, hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 87.9%, 6, 47, 3.5 | 93.2%, 11, 15, 5.5 | 85.9%, 9, 39, 3.7 | 87.8%, 2, 52, 10.3 | 81.8%, 0, 65, 10.5 | 92.9%, 6, 15, 4.0 | 90.0%, 1, 30, 3.0 |
| Vision, split (A: left wrist, B: head) | 96.4%, 4, 12, 3.5 | 96.1%, 1, 14, 2.0 | 89.4%, 5, 31, 6.3 | 85.1%, 21, 45, 23.7 | 92.7%, 12, 14, 2.0 | 77.6%, 62, 4, 0.5 | 82.5%, 36, 18, 0.0 |
| Vision + F/T, 3 cameras | 93.4%, 3, 26, 2.5 | 95.3%, 0, 18, 2.5 | 85.0%, 0, 51, 9.0 | 91.6%, 0, 37, 9.0 | 60.2%, 0, 142, 18.0 | 70.7%, 0, 86, 4.5 | 87.1%, 0, 40, 2.0 |

**place_large_cam orientation gains, whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 86.8%, 2, 56, 33.0 | 80.0%, 3, 73, 26.5 | 87.9%, 16, 25, 11.0 | 80.1%, 3, 85, 14.0 | 84.6%, 5, 50, 12.0 | 76.2%, 1, 69, 12.5 | 90.9%, 1, 27, 8.0 |
| F/T (whole-task output) | 89.7%, 32, 13, 4.0 | 88.4%, 0, 44, 9.5 | 89.4%, 27, 9, 4.5 | 91.4%, 7, 31, 12.5 | 89.4%, 0, 38, 12.5 | 82.7%, 2, 49, 9.0 | 92.6%, 3, 20, 6.5 |
| Vision, split (A: left wrist, B: head) | 98.4%, 0, 7, 3.5 | 97.6%, 0, 9, 3.0 | 95.3%, 8, 8, 1.5 | 89.6%, 31, 15, 7.0 | 95.8%, 12, 3, 1.5 | 95.2%, 5, 9, 0.0 | 87.4%, 37, 2, 1.0 |
| Vision + F/T, 3 cameras | 96.6%, 10, 5, 2.5 | 97.9%, 2, 6, 2.5 | 97.4%, 1, 8, 2.5 | 97.5%, 1, 10, 3.5 | 79.0%, 8, 67, 16.5 | 81.3%, 1, 54, 4.5 | 88.7%, 12, 23, 2.0 |

