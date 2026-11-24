**large object, whole task: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| large-object Vision + F/T GRU | 96.6%, 10, 5, 2.5 | 88.6%, 3, 154, 7.8* | 95.1%, 4, 12, 3.0 |
| Pooled Vision + F/T GRU (medium + large) | 98.2%, 3, 5, 2.5 | 87.6%, 3, 168, 7.0* | 93.5%, 4, 17, 5.0 |

**large object, hole A: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| large-object Vision + F/T GRU | 97.9%, 8, 1, 0.5 | 85.5%, 3, 196, 9.6* | 93.8%, 20, 0, 0.0 |
| Pooled Vision + F/T GRU (medium + large) | 98.9%, 0, 5, 2.0 | 88.6%, 8, 149, 6.2* | 95.7%, 14, 0, 0.0 |

**large object, hole B: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| large-object Vision + F/T GRU | 93.4%, 3, 26, 2.5 | 70.5%, 0, 406, 18.0* | 73.5%, 1, 85, 14.5 |
| Pooled Vision + F/T GRU (medium + large) | 94.3%, 2, 23, 2.5 | 69.8%, 0, 415, 27.2* | 47.8%, 1, 168, 16.5 |

**middle object, whole task: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| middle-object Vision + F/T GRU | 88.5%, 2, 83, 8.0 | 94.3%, 8, 78, 4.4* | 83.5%, 2, 84, 11.3* |
| Pooled Vision + F/T GRU (medium + large) | 88.7%, 2, 82, 22.3 | 90.2%, 16, 130, 4.7* | 87.9%, 9, 54, 7.5 |

**middle object, hole A: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| middle-object Vision + F/T GRU | 93.3%, 2, 48, 8.3 | 77.6%, 68, 268, 16.6* | 72.0%, 0, 146, 24.3 |
| Pooled Vision + F/T GRU (medium + large) | 95.3%, 5, 30, 3.0 | 70.1%, 35, 413, 18.3* | 83.3%, 25, 62, 12.7 |

**middle object, hole B: object's own Vision + F/T GRU vs pooled Vision + F/T GRU (3 cameras)** (accuracy, FP, FN, onset lag; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| middle-object Vision + F/T GRU | 83.3%, 2, 122, 8.3* | 93.9%, 10, 81, 4.4* | 78.5%, 2, 110, 12.2* |
| Pooled Vision + F/T GRU (medium + large) | 83.4%, 3, 120, 20.0 | 90.4%, 22, 122, 7.4 | 83.0%, 11, 78, 7.5* |

