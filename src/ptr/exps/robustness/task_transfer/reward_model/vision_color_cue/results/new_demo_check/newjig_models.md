Cell: accuracy, FP frames, FN frames, mean onset lag in frames at P >= 0.85 [AUC]; whole raw episodes. Whole task = mean of A and B vs both holes labelled filled.
Live rule = min(A,B) >= 0.85 held for 5 steps: per episode the first trip relative to the first frame where both holes are labelled filled (lag in frames), 'none' = never trips, 'FALSE@t' = trips in an episode without a labelled success.

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| vision-only, previous (old data) | 72.6%, 4, 159, 53.3* [AUC 0.85] | 80.0%, 6, 113, never [AUC 0.40] | 81.0%, 0, 113, never [AUC 0.47] | 004: none; 006: none; 013: none |
| vision-only, NEW (old + new data) | 98.8%, 4, 3, 0.8 [AUC 1.00] | 97.1%, 3, 14, 1.5 [AUC 1.00] | 98.2%, 4, 7, 0.8 [AUC 1.00] | 004: +6; 006: +112; 013: +6 |
| fused vision+F/T, previous (deployed) | 69.9%, 15, 164, 46.2 [AUC 0.87] | 87.4%, 2, 73, 2.8 [AUC 0.61] | 83.0%, 0, 101, 9.0* [AUC 0.75] | 004: none; 006: none; 013: none |
| fused vision+F/T, NEW (old + new data) | 99.0%, 3, 3, 0.8 [AUC 1.00] | 90.1%, 3, 56, 0.0 [AUC 0.99] | 90.4%, 3, 54, 0.0 [AUC 0.98] | 004: +4; 006: +3; 013: +4 |

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task | Live rule per episode |
|---|---|---|---|---|
| vision-only, previous (old data) | 98.2%, 15, 0, 0.0 [AUC 1.00] | 98.4%, 0, 13, 4.0 [AUC 1.00] | 99.3%, 2, 4, 2.0 [AUC 1.00] | 000: +8; 001: +5 |
| vision-only, NEW (old + new data) | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.3%, 1, 13, 3.3 [AUC 1.00] | 99.4%, 1, 4, 2.0 [AUC 1.00] | 000: +8; 001: +5 |
| fused vision+F/T, previous (deployed) | 98.0%, 16, 0, 0.0 [AUC 1.00] | 98.4%, 1, 12, 3.3 [AUC 1.00] | 99.0%, 1, 7, 3.0 [AUC 1.00] | 000: +10; 001: +5 |
| fused vision+F/T, NEW (old + new data) | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.7%, 2, 9, 2.3 [AUC 1.00] | 99.3%, 1, 5, 2.0 [AUC 1.00] | 000: +9; 001: +4 |

