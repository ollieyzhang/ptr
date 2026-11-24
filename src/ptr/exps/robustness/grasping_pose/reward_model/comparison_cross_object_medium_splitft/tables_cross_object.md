**large-object models on large-object demos (same object (reference)): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 85.2%, 22, 43, 6.0 | 93.2%, 23, 70, 4.1 | 77.5%, 73, 0, 0.0 |
| F/T GRU (whole-task output) | 84.1%, 33, 37, 4.0 | 88.6%, 66, 91, 2.9* | 91.7%, 25, 2, 1.0 |
| Vision, split cameras | 97.9%, 0, 9, 4.0 | 90.5%, 26, 105, 5.9 | 91.7%, 2, 25, 4.5 |
| F/T + Vision GRU (3 cameras) | 98.2%, 2, 6, 2.0 | 92.2%, 11, 96, 6.0 | 96.6%, 11, 0, 0.0 |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 97.5%, 0, 11, 4.0 | 91.9%, 5, 107, 5.1* | 90.1%, 1, 31, 7.5 |

**large-object models on large-object demos (same object (reference)): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 82.0%, 14, 65, 3.0 | 91.5%, 15, 102, 7.6 | 76.9%, 75, 0, 0.0 |
| Vision, split cameras | 98.6%, 0, 6, 2.5 | 94.2%, 10, 70, 4.4 | 84.9%, 2, 47, 20.0 |
| F/T + Vision GRU (3 cameras) | 99.3%, 1, 2, 0.0 | 93.3%, 9, 83, 6.2 | 93.8%, 20, 0, 0.0 |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 98.2%, 0, 8, 2.5 | 95.3%, 6, 58, 4.3 | 95.4%, 4, 11, 0.0 |

**large-object models on large-object demos (same object (reference)): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 94.3%, 7, 18, 4.0 | 91.4%, 14, 105, 4.8 | 91.4%, 3, 25, 3.0 |
| Vision, split cameras | 90.4%, 1, 41, 5.0 | 78.7%, 47, 246, 12.0 | 87.0%, 2, 40, 1.5 |
| F/T + Vision GRU (3 cameras) | 95.7%, 3, 16, 2.5 | 78.1%, 12, 290, 16.9 | 91.0%, 3, 26, 0.5 |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 96.6%, 1, 14, 5.0 | 79.1%, 2, 286, 10.4* | 48.5%, 0, 167, 17.5 |

**large-object models on middle-object demos (CROSS-OBJECT): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 89.8%, 33, 43, 14.3 | 89.0%, 4, 161, 14.0* | 76.6%, 16, 106, 46.0* |
| F/T GRU (whole-task output) | 91.6%, 45, 17, 5.0 | 87.9%, 38, 143, 13.0* | 70.9%, 42, 110, 63.7* |
| Vision, split cameras | 63.1%, 29, 245, never* | 80.4%, 92, 202, 6.0* | 76.8%, 10, 111, 122.0* |
| F/T + Vision GRU (3 cameras) | 67.0%, 0, 245, never* | 84.9%, 0, 226, never* | 78.7%, 0, 111, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 70.1%, 0, 222, 37.0* | 86.4%, 10, 194, 7.3* | 80.8%, 26, 74, 6.0 |

**large-object models on middle-object demos (CROSS-OBJECT): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 76.8%, 33, 139, 13.0 | 73.3%, 1, 398, 11.8* | 58.8%, 27, 188, 12.7 |
| Vision, split cameras | 47.6%, 10, 379, never* | 53.3%, 27, 672, 24.5* | 44.8%, 6, 282, 173.0* |
| F/T + Vision GRU (3 cameras) | 48.9%, 0, 379, never* | 54.2%, 0, 686, never* | 46.0%, 0, 282, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 49.2%, 2, 375, 80.0* | 55.6%, 0, 664, 52.3* | 52.3%, 3, 246, 59.0* |

**large-object models on middle-object demos (CROSS-OBJECT): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 91.6%, 10, 52, 12.5 | 87.0%, 38, 156, 15.0* | 77.2%, 17, 102, 46.4 |
| Vision, split cameras | 38.1%, 459, 0, 0.0 | 15.1%, 1271, 0, 0.0 | 25.7%, 388, 0, 0.0 |
| F/T + Vision GRU (3 cameras) | 61.9%, 0, 283, never* | 84.9%, 0, 226, never* | 74.3%, 0, 134, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 62.1%, 222, 59, 1.2 | 18.1%, 1223, 3, 0.0 | 38.3%, 318, 4, 0.0 |

**middle-object models on large-object demos (CROSS-OBJECT): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 80.6%, 82, 3, 1.5 | 83.4%, 167, 61, 2.5 | 83.6%, 53, 0, 0.0 |
| F/T GRU (whole-task output) | 77.2%, 43, 57, 2.5 | 82.3%, 58, 186, 17.1 | 89.5%, 8, 26, 9.0 |
| Vision, split cameras | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |
| F/T + Vision GRU (3 cameras) | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |

**middle-object models on large-object demos (CROSS-OBJECT): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 76.1%, 97, 8, 4.0 | 79.5%, 272, 10, 0.7 | 74.4%, 83, 0, 0.0 |
| Vision, split cameras | 77.0%, 0, 101, never* | 76.2%, 0, 327, never* | 83.0%, 0, 55, never* |
| F/T + Vision GRU (3 cameras) | 77.0%, 0, 101, never* | 76.2%, 0, 327, never* | 83.0%, 0, 55, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 77.0%, 0, 101, never* | 76.2%, 0, 327, never* | 83.0%, 0, 55, never* |

**middle-object models on large-object demos (CROSS-OBJECT): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 95.2%, 8, 13, 3.0 | 81.0%, 47, 215, 6.4 | 56.8%, 21, 119, 0.5 |
| Vision, split cameras | 73.1%, 48, 70, 19.5 | 65.6%, 74, 399, 42.4* | 61.4%, 14, 111, 0.0* |
| F/T + Vision GRU (3 cameras) | 67.4%, 0, 143, never* | 63.5%, 0, 502, never* | 43.2%, 0, 184, never* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 68.6%, 0, 138, 70.0* | 63.3%, 3, 502, 85.0* | 42.6%, 3, 183, 0.0* |

**middle-object models on middle-object demos (same object (reference)): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 80.6%, 38, 106, 26.3 | 94.1%, 11, 78, 6.5 | 89.1%, 34, 23, 5.8 |
| F/T GRU (whole-task output) | 73.5%, 41, 156, 14.3 | 90.0%, 9, 141, 11.0 | 78.4%, 38, 75, 14.0 |
| Vision, split cameras | 94.3%, 1, 41, 7.0 | 90.5%, 47, 95, 0.0* | 84.9%, 10, 69, 2.0* |
| F/T + Vision GRU (3 cameras) | 88.5%, 2, 83, 8.0 | 94.3%, 8, 78, 4.4* | 83.5%, 2, 84, 11.3* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 86.9%, 4, 93, 10.3 | 90.1%, 34, 114, 3.7* | 84.9%, 4, 75, 8.0* |

**middle-object models on middle-object demos (same object (reference)): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 74.9%, 55, 131, 7.0 | 82.1%, 14, 254, 13.9 | 81.6%, 29, 67, 11.7 |
| Vision, split cameras | 96.1%, 2, 27, 3.3 | 83.4%, 3, 246, 16.1* | 97.3%, 2, 12, 3.7 |
| F/T + Vision GRU (3 cameras) | 93.3%, 2, 48, 8.3 | 77.6%, 68, 268, 16.6* | 72.0%, 0, 146, 24.3 |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 89.4%, 2, 77, 4.7 | 88.4%, 5, 169, 13.4 | 94.1%, 8, 23, 5.3 |

**middle-object models on middle-object demos (same object (reference)): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 83.3%, 5, 119, 21.2 | 93.7%, 11, 84, 6.9 | 91.6%, 13, 31, 5.2 |
| Vision, split cameras | 87.6%, 0, 92, 7.0* | 88.4%, 77, 97, 0.8* | 78.5%, 8, 104, 4.0* |
| F/T + Vision GRU (3 cameras) | 83.3%, 2, 122, 8.3* | 93.9%, 10, 81, 4.4* | 78.5%, 2, 110, 12.2* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 82.1%, 3, 130, 9.5 | 89.8%, 33, 119, 4.0* | 79.7%, 3, 103, 7.0* |

