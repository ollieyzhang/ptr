F/T per-hole models on evaluation_teleop2 episode_000, episode_001 (458 frames). No relative pose. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).

| Scope | base | base+OrnWrench2 | all conditions |
|---|---|---|---|
| whole task | 87.8%, 38, 18, 6.5 | 88.4%, 32, 21, 6.5 | 92.6%, 34, 0, 0.0 |
| hole A | 84.7%, 55, 15, 5.5 | 84.9%, 42, 27, 6.5 | 84.7%, 55, 15, 5.5 |
| hole B | 92.6%, 5, 29, 6.3 | 93.0%, 1, 31, 6.7 | 99.1%, 1, 3, 0.3 |

**Per episode**
| Episode / scope | frames | base | base+OrnWrench2 | all conditions |
|---|---|---|---|---|
| episode_000 / whole task | 231 | 77.1%, 37, 16, 12.0 | 78.4%, 32, 18, 12.0 | 85.3%, 34, 0, 0.0 |
| episode_000 / hole A | 231 | 79.7%, 47, 0, 0.0 | 80.5%, 35, 10, 0.0 | 76.2%, 55, 0, 0.0 |
| episode_000 / hole B | 231 | 87.0%, 4, 26, 9.0 | 87.4%, 1, 28, 9.5 | 98.3%, 1, 3, 0.5 |
| episode_001 / whole task | 227 | 98.7%, 1, 2, 1.0 | 98.7%, 0, 3, 1.0 | 100.0%, 0, 0, 0.0 |
| episode_001 / hole A | 227 | 89.9%, 8, 15, 11.0 | 89.4%, 7, 17, 13.0 | 93.4%, 0, 15, 11.0 |
| episode_001 / hole B | 227 | 98.2%, 1, 3, 1.0 | 98.7%, 0, 3, 1.0 | 100.0%, 0, 0, 0.0 |
