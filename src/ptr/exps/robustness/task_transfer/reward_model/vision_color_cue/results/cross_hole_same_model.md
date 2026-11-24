Cross-hole transfer on the same object, same encoder + attention module + head (the model of hole X run as it is on hole Y's crop; no retraining). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: best single threshold (ORACLE, uses test labels).

**large object**
| Model trained for | Test on hole A crop | Test on hole B crop |
|---|---|---|
| hole A model | 99.4%, 0, 4, 1.5 [AUC 1.00]<br>oracle threshold 0.82: 99.4% (same hole) | 77.3%, 8, 132, 51.5 [AUC 0.85]<br>oracle threshold 0.46: 81.7% (other hole) |
| hole B model | 84.5%, 15, 81, 5.0* [AUC 0.89]<br>oracle threshold 0.68: 85.9% (other hole) | 98.1%, 7, 5, 2.5 [AUC 1.00]<br>oracle threshold 0.97: 98.9% (same hole) |

**middle object**
| Model trained for | Test on hole A crop | Test on hole B crop |
|---|---|---|
| hole A model | 99.4%, 0, 5, 1.0 [AUC 1.00]<br>oracle threshold 0.38: 99.8% (same hole) | 82.3%, 0, 144, never [AUC 0.48]<br>oracle threshold 0.02: 82.3% (other hole) |
| hole B model | 79.9%, 0, 164, never [AUC 0.65]<br>oracle threshold 0.05: 79.9% (other hole) | 95.1%, 1, 39, 6.3 [AUC 1.00]<br>oracle threshold 0.17: 98.0% (same hole) |

