**large-object models on large-object demos (same object (reference)): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 89.7%, 32, 13, 4.0 | 89.8%, 61, 80, 4.3* | 66.0%, 98, 12, 3.0* |
| Vision, split cameras | 98.4%, 0, 7, 3.5 | 94.0%, 17, 66, 7.1 | 95.7%, 5, 9, 4.5 |
| F/T + Vision GRU (3 cameras) | 96.6%, 10, 5, 2.5 | 88.6%, 3, 154, 7.8* | 95.1%, 4, 12, 3.0 |

**large-object models on large-object demos (same object (reference)): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 98.9%, 1, 4, 2.0 | 94.1%, 9, 72, 3.6* | 89.8%, 2, 31, 13.0 |
| F/T + Vision GRU (3 cameras) | 97.9%, 8, 1, 0.5 | 85.5%, 3, 196, 9.6* | 93.8%, 20, 0, 0.0 |

**large-object models on large-object demos (same object (reference)): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 96.4%, 4, 12, 3.5 | 85.0%, 21, 185, 10.5 | 79.9%, 32, 33, 2.0 |
| F/T + Vision GRU (3 cameras) | 93.4%, 3, 26, 2.5 | 70.5%, 0, 406, 18.0* | 73.5%, 1, 85, 14.5 |

**large-object models on middle-object demos (CROSS-OBJECT): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 92.6%, 40, 15, 4.7 | 87.5%, 24, 163, 31.8* | 78.9%, 0, 110, 62.5* |
| Vision, split cameras | 67.0%, 0, 245, never* | 84.9%, 0, 226, never* | 78.7%, 0, 111, never* |
| F/T + Vision GRU (3 cameras) | 67.0%, 0, 245, never* | 84.9%, 0, 226, never* | 78.7%, 0, 111, never* |

**large-object models on middle-object demos (CROSS-OBJECT): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 48.9%, 0, 379, never* | 54.2%, 0, 686, never* | 46.0%, 0, 282, never* |
| F/T + Vision GRU (3 cameras) | 48.9%, 0, 379, never* | 54.2%, 0, 686, never* | 46.0%, 0, 282, never* |

**large-object models on middle-object demos (CROSS-OBJECT): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 70.9%, 33, 183, 0.0* | 67.5%, 438, 48, 0.4 | 74.3%, 0, 134, never* |
| F/T + Vision GRU (3 cameras) | 61.9%, 0, 283, never* | 84.9%, 0, 226, never* | 74.3%, 0, 134, never* |

**middle-object models on large-object demos (CROSS-OBJECT): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 77.2%, 43, 57, 2.5 | 82.3%, 58, 186, 17.1 | 89.5%, 8, 26, 9.0 |
| Vision, split cameras | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |
| F/T + Vision GRU (3 cameras) | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |

**middle-object models on large-object demos (CROSS-OBJECT): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 77.0%, 0, 101, never* | 76.2%, 0, 327, never* | 83.0%, 0, 55, never* |
| F/T + Vision GRU (3 cameras) | 77.0%, 0, 101, never* | 76.2%, 0, 327, never* | 83.0%, 0, 55, never* |

**middle-object models on large-object demos (CROSS-OBJECT): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 73.1%, 48, 70, 19.5 | 65.6%, 74, 399, 42.4* | 61.4%, 14, 111, 0.0* |
| F/T + Vision GRU (3 cameras) | 67.4%, 0, 143, never* | 63.5%, 0, 502, never* | 43.2%, 0, 184, never* |

**middle-object models on middle-object demos (same object (reference)): whole task** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 73.5%, 41, 156, 14.3 | 90.0%, 9, 141, 11.0 | 78.4%, 38, 75, 14.0 |
| Vision, split cameras | 94.3%, 1, 41, 7.0 | 90.5%, 47, 95, 0.0* | 84.9%, 10, 69, 2.0* |
| F/T + Vision GRU (3 cameras) | 88.5%, 2, 83, 8.0 | 94.3%, 8, 78, 4.4* | 83.5%, 2, 84, 11.3* |

**middle-object models on middle-object demos (same object (reference)): hole A** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 96.1%, 2, 27, 3.3 | 83.4%, 3, 246, 16.1* | 97.3%, 2, 12, 3.7 |
| F/T + Vision GRU (3 cameras) | 93.3%, 2, 48, 8.3 | 77.6%, 68, 268, 16.6* | 72.0%, 0, 146, 24.3 |

**middle-object models on middle-object demos (same object (reference)): hole B** (cell: accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| Vision, split cameras | 87.6%, 0, 92, 7.0* | 88.4%, 77, 97, 0.8* | 78.5%, 8, 104, 4.0* |
| F/T + Vision GRU (3 cameras) | 83.3%, 2, 122, 8.3* | 93.9%, 10, 81, 4.4* | 78.5%, 2, 110, 12.2* |

