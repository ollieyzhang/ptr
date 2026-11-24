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
| F/T (per-hole outputs) | 82.0%, 14, 65, 3.0 | 81.3%, 0, 71, 34.0 | 90.0%, 11, 23, 6.7 | 77.8%, 3, 95, 18.3* | 88.5%, 8, 33, 14.0 | 81.0%, 6, 50, 16.0 | 88.0%, 0, 37, 2.5 |
| Vision, split (A: left wrist, B: head) | 98.6%, 0, 6, 2.5 | 87.4%, 0, 48, 27.0 | 96.8%, 0, 11, 1.3 | 93.9%, 1, 26, 5.2 | 99.4%, 2, 0, 0.0 | 95.6%, 0, 13, 2.0 | 98.4%, 0, 5, 2.5 |
| Vision + F/T, 3 cameras | 99.3%, 1, 2, 0.0 | 90.5%, 1, 35, 10.0 | 97.9%, 1, 6, 0.3 | 93.9%, 0, 27, 5.8 | 97.2%, 6, 4, 1.0 | 94.6%, 11, 5, 0.5 | 96.4%, 10, 1, 0.5 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 98.2%, 0, 8, 2.5 | 87.1%, 0, 49, 10.5 | 96.8%, 0, 11, 1.7 | 87.8%, 0, 54, 10.2 | 98.0%, 3, 4, 4.0 | 91.8%, 0, 24, 7.0 | 97.4%, 0, 8, 3.5 |

**place_large_cam orientation gains, hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 94.3%, 7, 18, 4.0 | 94.2%, 4, 18, 8.0 | 90.0%, 18, 16, 3.0 | 87.6%, 10, 45, 13.7 | 85.7%, 5, 46, 11.0 | 96.9%, 3, 6, 2.0 | 93.2%, 4, 17, 2.5 |
| Vision, split (A: left wrist, B: head) | 90.4%, 1, 41, 5.0 | 95.5%, 0, 17, 8.0 | 91.5%, 2, 27, 4.7 | 84.6%, 0, 68, 17.3 | 96.9%, 4, 7, 2.5 | 95.9%, 10, 2, 0.5 | 97.1%, 4, 5, 2.0 |
| Vision + F/T, 3 cameras | 95.7%, 3, 16, 2.5 | 96.6%, 6, 7, 1.0 | 96.8%, 2, 9, 1.7 | 93.2%, 2, 28, 8.0 | 94.1%, 1, 20, 10.0 | 96.9%, 2, 7, 2.0 | 97.4%, 7, 1, 0.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 96.6%, 1, 14, 5.0 | 95.0%, 0, 19, 8.5 | 90.9%, 1, 30, 4.3 | 85.1%, 0, 66, 17.3 | 94.1%, 3, 18, 9.0 | 98.0%, 1, 5, 2.5 | 96.8%, 1, 9, 4.0 |

**place_large_cam orientation gains, whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | 85.2%, 22, 43, 6.0 | 92.4%, 0, 29, 10.5 | 94.1%, 12, 8, 4.0 | 85.1%, 8, 58, 17.0 | 91.3%, 5, 26, 10.5 | 90.8%, 4, 23, 3.0 | 96.8%, 3, 7, 2.5 |
| F/T (whole-task output) | 84.1%, 33, 37, 4.0 | 92.1%, 3, 27, 7.0 | 89.4%, 27, 9, 4.5 | 94.1%, 3, 23, 9.0 | 89.9%, 10, 26, 13.0 | 83.0%, 1, 49, 9.5 | 93.2%, 14, 7, 3.5 |
| Vision, split (A: left wrist, B: head) | 97.9%, 0, 9, 4.0 | 95.8%, 0, 16, 7.5 | 96.8%, 0, 11, 2.5 | 94.8%, 0, 23, 9.5 | 97.5%, 6, 3, 1.5 | 94.2%, 9, 8, 0.0 | 97.4%, 4, 4, 2.0 |
| Vision + F/T, 3 cameras | 98.2%, 2, 6, 2.0 | 97.6%, 4, 5, 1.0 | 97.9%, 1, 6, 0.5 | 98.0%, 0, 9, 2.5 | 92.4%, 6, 21, 9.0 | 96.6%, 3, 7, 1.5 | 94.2%, 17, 1, 0.5 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 97.5%, 0, 11, 4.0 | 95.0%, 0, 19, 8.5 | 95.9%, 0, 14, 3.5 | 91.9%, 0, 36, 13.5 | 94.4%, 4, 16, 8.0 | 94.9%, 0, 15, 2.5 | 97.7%, 0, 7, 3.5 |

