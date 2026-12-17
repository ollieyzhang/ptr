Cross-object scoring with the large-object models retrained on training2 + training2.1 (`score_cross_object.py --large-runs training2.1`, raw tables: `tables_cross_object.md`).
Large-object models: F/T (per-hole outputs), Vision split (A: left wrist, B: head), F/T + Vision split (A: left wrist + F/T, B: head + F/T).
Middle-object models are NOT retrained (no new middle demos): F/T whole-task output, Vision split (A: left wrist, B: head + right wrist), F/T + Vision 3 cameras; they have no per-hole F/T or split F/T + Vision row.
Cell: accuracy, FP frames, FN frames, onset lag in frames (never = success never detected, * = some onsets missed). Hole A/B of one object are assumed to match hole A/B of the other.

**large-object models on large-object demos (same object (reference)): whole task**
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 85.2%, 22, 43, 6.0 | 93.2%, 23, 70, 4.1 | 77.5%, 73, 0, 0.0 |
| Vision, split cameras | 97.9%, 0, 9, 4.0 | 90.5%, 26, 105, 5.9 | 91.7%, 2, 25, 4.5 |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 97.5%, 0, 11, 4.0 | 91.9%, 5, 107, 5.1* | 90.1%, 1, 31, 7.5 |

**large-object models on middle-object demos (CROSS-OBJECT): whole task**
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (per-hole outputs) | 89.8%, 33, 43, 14.3 | 89.0%, 4, 161, 14.0* | 76.6%, 16, 106, 46.0* |
| Vision, split cameras | 63.1%, 29, 245, never* | 80.4%, 92, 202, 6.0* | 76.8%, 10, 111, 122.0* |
| F/T + Vision, split (A: left wrist + F/T, B: head + F/T) | 70.1%, 0, 222, 37.0* | 86.4%, 10, 194, 7.3* | 80.8%, 26, 74, 6.0 |

**middle-object models on large-object demos (CROSS-OBJECT): whole task**
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 77.2%, 43, 57, 2.5 | 82.3%, 58, 186, 17.1 | 89.5%, 8, 26, 9.0 |
| Vision, split cameras | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |
| F/T + Vision GRU (3 cameras) | 85.6%, 0, 63, never* | 82.3%, 0, 244, never* | 89.8%, 0, 33, never* |

**middle-object models on middle-object demos (same object (reference)): whole task**
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| F/T GRU (whole-task output) | 73.5%, 41, 156, 14.3 | 90.0%, 9, 141, 11.0 | 78.4%, 38, 75, 14.0 |
| Vision, split cameras | 94.3%, 1, 41, 7.0 | 90.5%, 47, 95, 0.0* | 84.9%, 10, 69, 2.0* |
| F/T + Vision GRU (3 cameras) | 88.5%, 2, 83, 8.0 | 94.3%, 8, 78, 4.4* | 83.5%, 2, 84, 11.3* |

