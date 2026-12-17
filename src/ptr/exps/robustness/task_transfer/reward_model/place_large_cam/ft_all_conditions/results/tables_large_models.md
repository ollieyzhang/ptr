place_large_cam F/T per-hole models (no relative pose). Whole raw episodes, P >= 0.85. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).

**large (same object): episode_000, episode_001 (618 frames per hole)**
| Scope | large base (14 eps) | large all conditions (34 eps) |
|---|---|---|
| whole task | 89.8%, 20, 43, 6.0 | 92.4%, 38, 9, 3.0 |
| hole A | 87.2%, 14, 65, 3.0 | 93.4%, 35, 6, 1.5 |
| hole B | 96.1%, 6, 18, 4.0 | 93.5%, 13, 27, 3.0 |

| Episode / scope | large base (14 eps) | large all conditions (34 eps) |
|---|---|---|
| episode_000 / whole task | 92.6%, 0, 25, 10.0 | 97.6%, 0, 8, 6.0 |
| episode_000 / hole A | 86.1%, 0, 47, 4.0 | 97.9%, 2, 5, 3.0 |
| episode_000 / hole B | 95.3%, 2, 14, 8.0 | 97.6%, 2, 6, 6.0 |
| episode_001 / whole task | 86.5%, 20, 18, 2.0 | 86.1%, 38, 1, 0.0 |
| episode_001 / hole A | 88.6%, 14, 18, 2.0 | 87.9%, 33, 1, 0.0 |
| episode_001 / hole B | 97.2%, 4, 4, 0.0 | 88.6%, 11, 21, 0.0 |

**middle (other object): episode_000, episode_001 (815 frames per hole)**
| Scope | large base (14 eps) | large all conditions (34 eps) |
|---|---|---|
| whole task | 94.1%, 33, 15, 7.5 | 94.8%, 38, 4, 1.5 |
| hole A | 91.4%, 33, 37, 18.0 | 90.3%, 55, 24, 6.5 |
| hole B | 96.0%, 10, 23, 7.0 | 94.7%, 38, 5, 1.7 |

| Episode / scope | large base (14 eps) | large all conditions (34 eps) |
|---|---|---|
| episode_000 / whole task | 90.2%, 32, 11, 11.0 | 91.1%, 37, 2, 1.0 |
| episode_000 / hole A | 91.8%, 32, 4, 4.0 | 85.7%, 51, 12, 10.0 |
| episode_000 / hole B | 95.2%, 5, 16, 8.0 | 95.7%, 16, 3, 1.5 |
| episode_001 / whole task | 98.7%, 1, 4, 4.0 | 99.2%, 1, 2, 2.0 |
| episode_001 / hole A | 90.9%, 1, 33, 32.0 | 95.7%, 4, 12, 3.0 |
| episode_001 / hole B | 96.8%, 5, 7, 5.0 | 93.6%, 22, 2, 2.0 |

