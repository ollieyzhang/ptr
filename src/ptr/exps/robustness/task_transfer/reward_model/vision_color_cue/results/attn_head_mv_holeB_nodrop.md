Hole B, trained on the MIDDLE object only (frozen SigLIP2 tokens + attention head + GRU, augmented crops). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC].

| Model | Test set, views used | Result |
|---|---|---|
| right wrist + head | middle evaluation (same object), rw+head | 82.3%, 0, 144, never [AUC 0.47] |
| right wrist + head | large evaluation (transfer), head | 76.9%, 0, 143, never [AUC 0.30] |
| right wrist + head | middle evaluation (same object), head | 82.3%, 0, 144, never [AUC 0.47] |
