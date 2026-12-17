place_large_cam F/T per-hole models (no relative pose). Whole raw episodes, P >= 0.85. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed).

**large evaluation: episode_000, episode_001 (618 frames per hole)**
| Scope | middle only (31 eps) | large only (34 eps) | pooled (65 eps) |
|---|---|---|---|
| whole task | 85.1%, 83, 9, 0.5 | 92.4%, 38, 9, 3.0 | 96.6%, 0, 21, 3.0 |
| hole A | 79.3%, 95, 33, 15.0 | 93.4%, 35, 6, 1.5 | 94.5%, 0, 34, 4.0 |
| hole B | 93.5%, 16, 24, 1.0 | 93.5%, 13, 27, 3.0 | 96.6%, 7, 14, 2.0 |

| Episode / scope | middle only (31 eps) | large only (34 eps) | pooled (65 eps) |
|---|---|---|---|
| episode_000 / whole task | 97.0%, 2, 8, 1.0 | 97.6%, 0, 8, 6.0 | 97.6%, 0, 8, 4.0 |
| episode_000 / hole A | 88.1%, 7, 33, 30.0 | 97.9%, 2, 5, 3.0 | 94.4%, 0, 19, 5.0 |
| episode_000 / hole B | 95.0%, 3, 14, 2.0 | 97.6%, 2, 6, 6.0 | 98.5%, 1, 4, 4.0 |
| episode_001 / whole task | 70.8%, 81, 1, 0.0 | 86.1%, 38, 1, 0.0 | 95.4%, 0, 13, 2.0 |
| episode_001 / hole A | 68.7%, 88, 0, 0.0 | 87.9%, 33, 1, 0.0 | 94.7%, 0, 15, 3.0 |
| episode_001 / hole B | 91.8%, 13, 10, 0.0 | 88.6%, 11, 21, 0.0 | 94.3%, 6, 10, 0.0 |

**middle evaluation: episode_000, episode_001 (815 frames per hole)**
| Scope | middle only (31 eps) | large only (34 eps) | pooled (65 eps) |
|---|---|---|---|
| whole task | 95.7%, 35, 0, 0.0 | 94.8%, 38, 4, 1.5 | 95.8%, 26, 8, 4.0 |
| hole A | 91.5%, 54, 15, 5.5 | 90.3%, 55, 24, 6.5 | 92.8%, 25, 34, 13.0 |
| hole B | 99.5%, 1, 3, 0.3 | 94.7%, 38, 5, 1.7 | 98.4%, 3, 10, 3.3 |

| Episode / scope | middle only (31 eps) | large only (34 eps) | pooled (65 eps) |
|---|---|---|---|
| episode_000 / whole task | 92.0%, 35, 0, 0.0 | 91.1%, 37, 2, 1.0 | 93.2%, 25, 5, 5.0 |
| episode_000 / hole A | 87.7%, 54, 0, 0.0 | 85.7%, 51, 12, 10.0 | 93.2%, 25, 5, 0.0 |
| episode_000 / hole B | 99.1%, 1, 3, 0.5 | 95.7%, 16, 3, 1.5 | 98.2%, 2, 6, 3.0 |
| episode_001 / whole task | 100.0%, 0, 0, 0.0 | 99.2%, 1, 2, 2.0 | 98.9%, 1, 3, 3.0 |
| episode_001 / hole A | 96.0%, 0, 15, 11.0 | 95.7%, 4, 12, 3.0 | 92.3%, 0, 29, 26.0 |
| episode_001 / hole B | 100.0%, 0, 0, 0.0 | 93.6%, 22, 2, 2.0 | 98.7%, 1, 4, 4.0 |

