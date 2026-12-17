F/T per-hole models trained on place_middle_cam, scored on place_large_cam evaluation_teleop_training2 episode_000, episode_001 (618 frames per hole, whole raw episodes, P >= 0.85). No relative pose. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).

| Scope | base (8 eps) | base+OrnWrench2 (11 eps) | all conditions (31 eps) |
|---|---|---|---|
| whole task | 86.2%, 82, 3, 1.5 | 86.7%, 78, 4, 0.0 | 85.1%, 83, 9, 0.5 |
| hole A | 83.0%, 97, 8, 4.0 | 82.4%, 93, 16, 8.0 | 79.3%, 95, 33, 15.0 |
| hole B | 96.6%, 8, 13, 3.0 | 97.2%, 4, 13, 1.5 | 93.5%, 16, 24, 1.0 |

**Per episode**
| Episode / scope | base (8 eps) | base+OrnWrench2 (11 eps) | all conditions (31 eps) |
|---|---|---|---|
| episode_000 / whole task | 95.0%, 14, 3, 3.0 | 96.7%, 7, 4, 0.0 | 97.0%, 2, 8, 1.0 |
| episode_000 / hole A | 92.0%, 19, 8, 8.0 | 90.2%, 17, 16, 16.0 | 88.1%, 7, 33, 30.0 |
| episode_000 / hole B | 96.7%, 8, 3, 3.0 | 96.7%, 4, 7, 0.0 | 95.0%, 3, 14, 2.0 |
| episode_001 / whole task | 75.8%, 68, 0, 0.0 | 74.7%, 71, 0, 0.0 | 70.8%, 81, 1, 0.0 |
| episode_001 / hole A | 72.2%, 78, 0, 0.0 | 73.0%, 76, 0, 0.0 | 68.7%, 88, 0, 0.0 |
| episode_001 / hole B | 96.4%, 0, 10, 3.0 | 97.9%, 0, 6, 3.0 | 91.8%, 13, 10, 0.0 |
