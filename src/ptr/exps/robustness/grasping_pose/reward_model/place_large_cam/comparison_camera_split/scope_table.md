**place_large_cam: No markers** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 89.8%, 27, 6, 3.0 | 63.6%, 0, 118, 2.0 | 94.8%, 7, 10, 1.0* |
| F/T GRU, whole-task output | - | - | 66.0%, 98, 12, 3.0* |
| Vision, split cameras | 89.8%, 2, 31, 13.0 | 79.9%, 32, 33, 2.0 | 95.7%, 5, 9, 4.5 |
| Vision + F/T GRU (3 cameras) | 93.8%, 20, 0, 0.0 | 73.5%, 1, 85, 14.5 | 95.1%, 4, 12, 3.0 |

**place_large_cam: Unshifted (original eval set)** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 81.7%, 4, 97, 2.0* | 82.9%, 6, 88, 3.5 | 85.1%, 8, 74, 33.0 |
| F/T GRU, whole-task output | - | - | 84.2%, 67, 20, 4.0 |
| Vision, split cameras | 99.1%, 1, 4, 2.0 | 97.1%, 4, 12, 3.5 | 98.7%, 0, 7, 3.5 |
| Vision + F/T GRU (3 cameras) | 98.4%, 8, 1, 0.5 | 94.7%, 3, 26, 2.5 | 97.3%, 10, 5, 2.5 |

**place_large_cam: Grasp shifts pooled** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 86.7%, 75, 108, 5.6 | 86.5%, 26, 160, 7.4 | 85.8%, 60, 135, 9.5 |
| F/T GRU, whole-task output | - | - | 89.8%, 61, 80, 4.3* |
| Vision, split cameras | 94.1%, 9, 72, 3.6* | 85.0%, 21, 185, 10.5 | 94.0%, 17, 66, 7.1 |
| Vision + F/T GRU (3 cameras) | 85.5%, 3, 196, 9.6* | 70.5%, 0, 406, 18.0* | 88.6%, 3, 154, 7.8* |

