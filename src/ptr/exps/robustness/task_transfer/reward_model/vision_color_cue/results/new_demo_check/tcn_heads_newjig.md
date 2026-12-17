Held-out whole raw episodes, threshold 0.85, seed 42, 50 epochs; data = old 31 + new 14 episodes. Cell: accuracy, FP frames, FN frames, onset lag at P >= 0.85 [AUC]. Live rule = min(A,B) >= 0.85 for 5 steps (lag in frames to the first both-filled frame).

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| joint TCN head (60-d) | 98.7%, 2, 9, 4.0 [AUC 1.00] | 94.2%, 3, 44, 5.7 [AUC 1.00] | 99.0%, 4, 4, 1.0 [AUC 1.00] | 000: +6; 001: +7 |

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| joint TCN head (60-d) | 98.0%, 8, 4, 1.0 [AUC 0.99] | 88.6%, 2, 66, 1.0 [AUC 0.99] | 89.2%, 4, 60, 0.8 [AUC 0.99] | 004: +4; 006: +5; 013: +7 |

