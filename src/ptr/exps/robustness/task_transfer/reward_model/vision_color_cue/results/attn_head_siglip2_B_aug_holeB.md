Hole B: frozen SigLIP2 patch tokens (siglip2_B) + learned-attention head (K=2) + GRU. Trained on one object, tested on whole raw episodes 000+001 of each evaluation set. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85; AUC in brackets.

| Train on | Test on middle | Test on large |
|---|---|---|
| middle (31 eps) | 82.3%, 0, 144, never [AUC 0.59] (same object) | 76.9%, 0, 143, never [AUC 0.74] (transfer) |
| large (34 eps) | 82.3%, 0, 144, never [AUC 0.31] (transfer) | 98.5%, 1, 8, 4.0 [AUC 1.00] (same object) |
