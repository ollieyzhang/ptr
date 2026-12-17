Hole A: frozen SigLIP2 patch tokens (siglip2_A) + learned-attention head (K=2) + GRU. Trained on one object, tested on whole raw episodes 000+001 of each evaluation set. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85; AUC in brackets.

| Train on | Test on middle | Test on large |
|---|---|---|
| middle (31 eps) | 98.4%, 0, 13, 0.5 [AUC 1.00] (same object) | 83.7%, 0, 101, never [AUC 0.73] (transfer) |
| large (34 eps) | 25.3%, 609, 0, 0.0 [AUC 0.58] (transfer) | 99.0%, 0, 6, 2.0 [AUC 1.00] (same object) |
