Vision + F/T per hole (SigLIP2 attention pooler + F/T wrench encoder + GRU), trained on the middle object's pooled demos (31 episodes). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]. Whole task = both holes filled vs mean of the two outputs >= 0.85. 'vision' = hole A left wrist; hole B right wrist (middle) / head crop (large; Brw = large right wrist as an extra).

| Test set | Variant, input | Hole A | Hole B | Whole task |
|---|---|---|---|---|
| middle (same object) | plain, vision on | 99.8%, 1, 1, 0.0 [AUC 1.00] | 96.8%, 1, 25, 5.3 [AUC 0.99] | 96.9%, 2, 23, 8.0 [AUC 0.99] |
| middle (same object) | vdrop, vision on | 97.7%, 17, 2, 0.0 [AUC 1.00] | 96.7%, 2, 25, 6.0 [AUC 0.99] | 95.7%, 14, 21, 7.5 [AUC 0.99] |
| middle (same object) | vdrop, F/T only | 90.3%, 73, 6, 2.0 [AUC 0.96] | 96.7%, 2, 25, 5.0 [AUC 0.99] | 92.6%, 40, 20, 7.5 [AUC 0.96] |
| large (transfer) | plain, vision on | 83.7%, 0, 101, never [AUC 0.85] | 83.2%, 29, 75, 2.5 [AUC 0.90] | 89.8%, 0, 63, never [AUC 0.88] |
| large (transfer) | vdrop, vision on | 88.3%, 60, 12, 3.5 [AUC 0.95] | 85.1%, 41, 51, 0.0 [AUC 0.92] | 84.8%, 66, 28, 1.0 [AUC 0.89] |
| large (transfer) | vdrop, F/T only | 79.1%, 127, 2, 0.0 [AUC 0.89] | 85.3%, 40, 51, 0.0 [AUC 0.92] | 79.8%, 98, 27, 0.0 [AUC 0.85] |
| large (transfer), B from large right wrist | plain, vision on | 83.7%, 0, 101, never [AUC 0.85] | 83.2%, 29, 75, 2.5 [AUC 0.90] | 89.8%, 0, 63, never [AUC 0.87] |
| large (transfer), B from large right wrist | vdrop, vision on | 88.3%, 60, 12, 3.5 [AUC 0.95] | 85.3%, 41, 50, 0.0 [AUC 0.92] | 84.6%, 67, 28, 1.0 [AUC 0.89] |
