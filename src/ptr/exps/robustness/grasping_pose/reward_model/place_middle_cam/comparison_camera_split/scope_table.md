**place_middle_cam: No markers** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 81.6%, 29, 67, 11.7 | 91.6%, 13, 31, 5.2 | 89.1%, 34, 23, 5.8 |
| F/T GRU, whole-task output | - | - | 78.4%, 38, 75, 14.0 |
| Vision, split cameras | 97.3%, 2, 12, 3.7 | 78.5%, 8, 104, 4.0* | 84.9%, 10, 69, 2.0* |
| Vision + F/T GRU (3 cameras) | 72.0%, 0, 146, 24.3 | 78.5%, 2, 110, 12.2* | 83.5%, 2, 84, 11.3* |

**place_middle_cam: Unshifted (original eval sets)** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 75.4%, 72, 224, 6.4* | 75.0%, 15, 285, 18.6* | 79.9%, 47, 195, 21.8* |
| F/T GRU, whole-task output | - | - | 74.9%, 51, 250, 14.0* |
| Vision, split cameras | 95.8%, 2, 48, 4.8 | 83.3%, 18, 182, 5.2* | 96.0%, 1, 47, 5.2 |
| Vision + F/T GRU (3 cameras) | 86.3%, 11, 154, 10.0* | 76.0%, 3, 285, 7.5* | 85.8%, 3, 168, 6.5* |

**place_middle_cam: Grasp shifts pooled** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU, per-hole outputs | 82.1%, 14, 254, 13.9 | 93.7%, 11, 84, 6.9 | 94.1%, 11, 78, 6.5 |
| F/T GRU, whole-task output | - | - | 90.0%, 9, 141, 11.0 |
| Vision, split cameras | 83.4%, 3, 246, 16.1* | 88.4%, 77, 97, 0.8* | 90.5%, 47, 95, 0.0* |
| Vision + F/T GRU (3 cameras) | 77.6%, 68, 268, 16.6* | 93.9%, 10, 81, 4.4* | 94.3%, 8, 78, 4.4* |

