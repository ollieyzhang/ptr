Hole B, trained on the MIDDLE object only (frozen SigLIP2 tokens, one attention pooler per view, GRU, augmented crops). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]. Right-wrist drop during training: 0.0.

| Model | Test set, views used | Result |
|---|---|---|
| right wrist + head | middle evaluation (same object), rw+head | 98.0%, 1, 15, 4.7 [AUC 1.00] |
| right wrist + head | large evaluation (transfer), rw+head | 76.9%, 0, 143, never [AUC 0.09] |
