Cross-hole transfer on the same object (no retraining): hole Y's tokens -> hole Y's own attention module -> the GRU + output layer of hole X's model. Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: best single threshold (ORACLE, uses test labels).

**large object**
| Success head from | Test hole A | Test hole B |
|---|---|---|
| hole A model | 99.4%, 0, 4, 1.5 [AUC 1.00]<br>oracle threshold 0.82: 99.4% (same hole) | 96.9%, 14, 5, 2.5 [AUC 0.98]<br>oracle threshold 0.90: 97.2% (other hole) |
| hole B model | 98.4%, 0, 10, 4.5 [AUC 1.00]<br>oracle threshold 0.52: 99.2% (other hole) | 98.1%, 7, 5, 2.5 [AUC 1.00]<br>oracle threshold 0.97: 98.9% (same hole) |

**middle object**
| Success head from | Test hole A | Test hole B |
|---|---|---|
| hole A model | 99.4%, 0, 5, 1.0 [AUC 1.00]<br>oracle threshold 0.38: 99.8% (same hole) | 85.4%, 0, 119, 61.3 [AUC 0.99]<br>oracle threshold 0.46: 98.3% (other hole) |
| hole B model | 79.3%, 169, 0, 0.0 [AUC 0.99]<br>oracle threshold 0.97: 97.3% (other hole) | 95.1%, 1, 39, 6.3 [AUC 1.00]<br>oracle threshold 0.17: 98.0% (same hole) |

