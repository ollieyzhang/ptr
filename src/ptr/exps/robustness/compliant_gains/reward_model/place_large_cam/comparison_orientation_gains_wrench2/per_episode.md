**place_large_cam orientation gains, hole A** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo 000 | demo 001 | wrench2 000 | wrench2 001 |
|---|---|---|---|---|
| F/T (per-hole outputs) | 79.7%, 0, 55, 2.0 | 86.9%, 0, 22, never* | 70.4%, 0, 63, 43.5 | 57.5%, 3, 68, 116.5 |
| Vision, split (A: left wrist, B: head) | 98.9%, 0, 3, 3.0 | 98.8%, 1, 1, 1.0 | 84.5%, 0, 33, 10.5 | 91.6%, 0, 14, 15.5 |
| Vision + F/T, 3 cameras | 99.3%, 1, 1, 1.0 | 95.8%, 7, 0, 0.0 | 85.0%, 1, 31, 10.0 | 90.4%, 0, 16, 18.5 |

**place_large_cam orientation gains, hole B** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo 000 | demo 001 | wrench2 000 | wrench2 001 |
|---|---|---|---|---|
| F/T (per-hole outputs) | 94.8%, 0, 14, 7.0 | 76.8%, 6, 33, 0.0 | 99.1%, 0, 2, 1.0 | 85.6%, 11, 13, 10.0 |
| Vision, split (A: left wrist, B: head) | 97.0%, 1, 7, 7.0 | 95.2%, 3, 5, 0.0 | 96.2%, 1, 7, 0.0 | 95.8%, 0, 7, 4.0 |
| Vision + F/T, 3 cameras | 97.8%, 1, 5, 5.0 | 86.3%, 2, 21, 0.0 | 95.3%, 0, 10, 1.0 | 95.2%, 0, 8, 4.0 |

**place_large_cam orientation gains, whole task** (cell: accuracy, FP frames, FN frames, success-detection lag in frames; never = no onset detected, * = some onsets missed)
| Model | demo 000 | demo 001 | wrench2 000 | wrench2 001 |
|---|---|---|---|---|
| F/T (per-hole outputs) | 87.5%, 0, 34, 9.0 | 85.7%, 2, 22, 57.0 | 90.6%, 0, 20, 8.0 | 66.5%, 3, 53, 45.0 |
| F/T (whole-task output) | 94.8%, 1, 13, 8.0 | 81.5%, 31, 0, 0.0 | 97.7%, 0, 5, 5.0 | 76.6%, 0, 39, 14.0 |
| Vision, split (A: left wrist, B: head) | 97.8%, 0, 6, 6.0 | 99.4%, 0, 1, 1.0 | 98.1%, 0, 4, 2.0 | 97.0%, 0, 5, 4.0 |
| Vision + F/T, 3 cameras | 98.2%, 0, 5, 5.0 | 94.0%, 10, 0, 0.0 | 98.6%, 1, 2, 1.0 | 97.0%, 1, 4, 4.0 |

