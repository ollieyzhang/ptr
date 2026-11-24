Hole B, trained on the MIDDLE object only (frozen SigLIP2 tokens + attention head + GRU, augmented crops). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC].

| Model | Test set, views used | Result |
|---|---|---|
| right wrist only | middle evaluation (same object), rw | 95.1%, 1, 39, 6.3 [AUC 1.00] |
| right wrist only | large evaluation (transfer), rw | 76.9%, 0, 143, never [AUC 0.38] |
| right wrist + head | middle evaluation (same object), rw+head | 82.3%, 0, 144, never [AUC 0.44] |
| right wrist + head | large evaluation (transfer), head | 76.9%, 0, 143, never [AUC 0.34] |
| right wrist + head | middle evaluation (same object), head | 82.3%, 0, 144, never [AUC 0.45] |
