**large object, whole task: object's own F/T GRU vs pooled F/T GRU** (accuracy, FP, FN, onset lag at 0.85; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| large-object F/T GRU | 89.7%, 32, 13, 4.0 | 89.8%, 61, 80, 4.3* | 66.0%, 98, 12, 3.0* |
| Pooled F/T GRU (medium + large) | 80.6%, 23, 62, 8.0* | 87.4%, 47, 126, 4.3* | 84.9%, 34, 15, 1.0* |

Onset lag (mean frames over detected onsets; detected/total) at thresholds (0.5, 0.7, 0.85):
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| large-object F/T GRU | 3.5 (2/2) / 3.5 (2/2) / 4.0 (2/2) | 5.2 (8/8) / 4.3 (7/8) / 4.3 (7/8) | 5.5 (2/2) / 2.0 (1/2) / 3.0 (1/2) |
| Pooled F/T GRU | 7.0 (1/2) / 7.0 (1/2) / 8.0 (1/2) | 4.1 (8/8) / 3.5 (6/8) / 4.3 (6/8) | 5.0 (2/2) / 5.5 (2/2) / 1.0 (1/2) |

**middle object, whole task: object's own F/T GRU vs pooled F/T GRU** (accuracy, FP, FN, onset lag at 0.85; never = no onset detected, * = some onsets missed)
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| middle-object F/T GRU | 73.5%, 41, 156, 14.3 | 90.0%, 9, 141, 11.0 | 78.4%, 38, 75, 14.0 |
| Pooled F/T GRU (medium + large) | 92.6%, 41, 14, 3.7 | 89.3%, 3, 157, 9.7* | 76.6%, 16, 106, 74.0* |

Onset lag (mean frames over detected onsets; detected/total) at thresholds (0.5, 0.7, 0.85):
| Model | Unshifted (moving episodes 0, 1) | Grasp shifts pooled | No markers |
|---|---|---|---|
| middle-object F/T GRU | 14.0 (3/3) / 14.0 (3/3) / 14.3 (3/3) | 10.6 (8/8) / 10.6 (8/8) / 11.0 (8/8) | 12.0 (4/4) / 12.0 (4/4) / 14.0 (4/4) |
| Pooled F/T GRU | 2.0 (3/3) / 2.7 (3/3) / 3.7 (3/3) | 9.1 (7/8) / 10.3 (7/8) / 9.7 (6/8) | 69.3 (3/4) / 72.7 (3/4) / 74.0 (3/4) |

