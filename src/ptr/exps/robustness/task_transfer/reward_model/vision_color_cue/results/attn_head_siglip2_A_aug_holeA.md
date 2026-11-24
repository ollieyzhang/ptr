Hole A: frozen SigLIP2 patch tokens (siglip2_A) + learned-attention head (K=2) + GRU. Trained on one object, tested on whole raw episodes 000+001 of each evaluation set. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85; AUC in brackets.

| Train on | Test on middle | Test on large |
|---|---|---|
| middle (31 eps) | 99.4%, 0, 5, 1.0 [AUC 1.00] (same object) | 83.7%, 0, 101, never [AUC 0.58] (transfer) |
| large (34 eps) | 62.1%, 147, 162, 64.0 [AUC 0.41] (transfer) | 99.4%, 0, 4, 1.5 [AUC 1.00] (same object) |
