demo: rot wrench 4, pose/vel 4/8 (training demos)  (2 episodes)
wrench2: rot wrench 2, pose/vel 4/8  (2 episodes)

**place_large_cam orientation gains, hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 |
|---|---|---|
| F/T (per-hole outputs) | 82.5%, 0, 77, 2.0* | 64.7%, 3, 131, 80.0 |
| Vision, split (A: left wrist, B: head) | 98.9%, 1, 4, 2.0 | 87.6%, 0, 47, 13.0 |
| Vision + F/T, 3 cameras | 97.9%, 8, 1, 0.5 | 87.4%, 1, 47, 14.2 |

**place_large_cam orientation gains, hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 |
|---|---|---|
| F/T (per-hole outputs) | 87.9%, 6, 47, 3.5 | 93.2%, 11, 15, 5.5 |
| Vision, split (A: left wrist, B: head) | 96.4%, 4, 12, 3.5 | 96.1%, 1, 14, 2.0 |
| Vision + F/T, 3 cameras | 93.4%, 3, 26, 2.5 | 95.3%, 0, 18, 2.5 |

**place_large_cam orientation gains, whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo | wrench2 |
|---|---|---|
| F/T (per-hole outputs) | 86.8%, 2, 56, 33.0 | 80.0%, 3, 73, 26.5 |
| F/T (whole-task output) | 89.7%, 32, 13, 4.0 | 88.4%, 0, 44, 9.5 |
| Vision, split (A: left wrist, B: head) | 98.4%, 0, 7, 3.5 | 97.6%, 0, 9, 3.0 |
| Vision + F/T, 3 cameras | 96.6%, 10, 5, 2.5 | 97.9%, 2, 6, 2.5 |

