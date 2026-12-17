Success-head transfer with each object's OWN attention module (no retraining): test object's tokens -> its own attention module -> the other object's GRU + output layer. Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: the best accuracy any single threshold would give on that test set (an ORACLE that uses the test labels, shown only to size the gap).

**Hole A** (left wrist on both objects)
| Success head (GRU + output) from | Test on middle (middle's own attention) | Test on large (large's own attention) |
|---|---|---|
| middle model | 99.4%, 0, 5, 1.0 [AUC 1.00]<br>oracle threshold 0.38: 99.8% (same object) | 85.6%, 0, 89, 29.0* [AUC 1.00]<br>oracle threshold 0.02: 99.4% (transfer) |
| large model | 52.0%, 391, 0, 0.0 [AUC 1.00]<br>oracle threshold 0.99: 95.0% (transfer) | 99.4%, 0, 4, 1.5 [AUC 1.00]<br>oracle threshold 0.82: 99.4% (same object) |

**Hole B** (large: head camera 200x133 crop; middle: right wrist camera)
| Success head (GRU + output) from | Test on middle (middle's own attention) | Test on large (large's own attention) |
|---|---|---|
| middle model | 95.1%, 1, 39, 6.3 [AUC 1.00]<br>oracle threshold 0.17: 98.0% (same object) | 76.9%, 0, 143, never [AUC 0.96]<br>oracle threshold 0.03: 92.2% (transfer) |
| large model | 63.7%, 296, 0, 0.0 [AUC 1.00]<br>oracle threshold 0.96: 98.4% (transfer) | 98.1%, 7, 5, 2.5 [AUC 1.00]<br>oracle threshold 0.97: 98.9% (same object) |

