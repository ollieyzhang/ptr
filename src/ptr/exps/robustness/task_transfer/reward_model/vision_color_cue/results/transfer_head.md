Transfer of the success head. Each object uses its own frozen SigLIP2 + attention module; the head (GRU on the attended raw SigLIP2 vector) is trained on one object and tested on both. Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC].

**Hole A** (left wrist on both objects)
| Head trained on | Test on middle | Test on large |
|---|---|---|
| middle | 99.6%, 0, 3, 1.0 [AUC 1.00] (same object) | 83.7%, 0, 101, never [AUC 0.93] (transfer) |
| large | 50.9%, 400, 0, 0.0 [AUC 0.80] (transfer) | 99.0%, 1, 5, 2.0 [AUC 1.00] (same object) |

**Hole B** (large: head camera 200x133 crop; middle: right wrist camera)
| Head trained on | Test on middle | Test on large |
|---|---|---|
| middle | 97.9%, 2, 15, 5.0 [AUC 1.00] (same object) | 31.9%, 421, 0, 0.0 [AUC 0.81] (transfer) |
| large | 17.7%, 671, 0, 0.0 [AUC 0.30] (transfer) | 98.2%, 1, 10, 4.5 [AUC 1.00] (same object) |

