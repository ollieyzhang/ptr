Held-out whole raw episodes, threshold 0.85, seed 42, 50 epochs; data = old 31 + new 14 episodes. Cell: accuracy, FP frames, FN frames, onset lag at P >= 0.85 [AUC]. Live rule = min(A,B) >= 0.85 for 5 steps (lag in frames to the first both-filled frame).

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| vision TCN head (30-d) | 97.8%, 1, 17, 3.0 [AUC 1.00] | 89.2%, 0, 88, 12.5* [AUC 0.97] | 98.0%, 0, 16, 5.5 [AUC 1.00] | 000: +22; 001: +24 |
| joint TCN head (60-d) | 95.3%, 27, 11, 4.0 [AUC 0.99] | 94.2%, 2, 45, 3.3 [AUC 1.00] | 97.7%, 11, 8, 0.5 [AUC 1.00] | 000: +6; 001: +7 |

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| vision TCN head (30-d) | 95.5%, 1, 26, 5.5 [AUC 1.00] | 81.0%, 0, 113, never [AUC 1.00] | 87.6%, 0, 74, 3.0* [AUC 1.00] | 004: none; 006: none; 013: none |
| joint TCN head (60-d) | 98.0%, 5, 7, 1.0 [AUC 1.00] | 93.9%, 7, 29, 0.8 [AUC 0.99] | 98.0%, 7, 5, 0.8 [AUC 0.99] | 004: +4; 006: +3; 013: +6 |

