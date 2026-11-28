### deployed model (fused_frozen_attn)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 98.4%, 0, 2, 2.0 [AUC 1.00] | 96.8%, 0, 4, 3.0 [AUC 1.00] | 98.4%, 0, 2, 2.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 98.2%, 5, 1, 1.0 [AUC 1.00] | 84.6%, 6, 45, 6.2* [AUC 0.89] | 84.6%, 8, 43, 6.2* [AUC 0.92] | trip +9 vs label |
| train_middle_20261127/episode_002 | 87.8%, 0, 34, never [AUC nan] | 83.9%, 0, 45, never [AUC 0.92] | 83.9%, 0, 45, never [AUC 0.85] | none |
| train_middle_20261127_fp4/episode_006 | 97.7%, 22, 6, 1.7 [AUC 0.99] | 98.8%, 0, 14, 3.3 [AUC 0.99] | 99.1%, 0, 11, 3.0 [AUC 1.00] | trip +10 vs label |
| train_middle_20261127_fp4/episode_007 | 93.1%, 31, 53, 2.2 [AUC 0.98] | 95.2%, 4, 54, 56.2 [AUC 0.97] | 95.5%, 6, 49, 115.4 [AUC 0.98] | trip +564 vs label |
| train_middle_20261127_fp4/episode_008 | 95.4%, 17, 15, 4.0 [AUC 0.99] | 94.4%, 0, 39, 5.0 [AUC 1.00] | 95.9%, 0, 29, 3.7 [AUC 1.00] | trip +6 vs label |
| train_middle_20261127_fp4/episode_009 | 96.0%, 21, 19, 3.0 [AUC 0.99] | 96.1%, 18, 21, 6.3 [AUC 0.97] | 98.0%, 10, 10, 5.0 [AUC 0.99] | trip +16 vs label |

### NEW model (fused_frozen_attn_20261127_fp7)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 100.0%, 0, 0, 0.0 [AUC 1.00] | 100.0%, 0, 0, 0.0 [AUC 1.00] | 100.0%, 0, 0, 0.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 100.0%, 0, 0, 0.0 [AUC 1.00] | 93.4%, 1, 21, 5.5 [AUC 0.99] | 95.5%, 4, 11, 5.1 [AUC 0.99] | trip +5 vs label |
| train_middle_20261127/episode_002 | 98.6%, 0, 4, never [AUC nan] | 90.0%, 0, 28, 5.5* [AUC 1.00] | 91.8%, 0, 23, 4.3 [AUC 1.00] | trip +40 vs label |
| train_middle_20261127_fp4/episode_006 | 99.6%, 0, 5, 1.3 [AUC 1.00] | 99.6%, 0, 5, 1.7 [AUC 0.99] | 99.7%, 0, 4, 1.3 [AUC 1.00] | trip +7 vs label |
| train_middle_20261127_fp4/episode_007 | 98.8%, 6, 8, 0.8 [AUC 1.00] | 98.3%, 3, 18, 113.4 [AUC 1.00] | 98.4%, 5, 14, 113.4 [AUC 1.00] | trip +564 vs label |
| train_middle_20261127_fp4/episode_008 | 99.3%, 0, 5, 0.5 [AUC 1.00] | 99.3%, 0, 5, 1.0 [AUC 1.00] | 99.7%, 0, 2, 0.7 [AUC 1.00] | trip +5 vs label |
| train_middle_20261127_fp4/episode_009 | 98.7%, 6, 7, 2.0 [AUC 1.00] | 96.5%, 5, 30, 3.7 [AUC 0.98] | 98.5%, 7, 8, 2.0 [AUC 1.00] | trip +8 vs label |

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.7%, 2, 9, 2.3 [AUC 1.00] | 99.3%, 1, 5, 2.0 [AUC 1.00] |
| new (fused_frozen_attn_20261127_fp7) | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.9%, 2, 7, 2.3 [AUC 1.00] | 99.3%, 1, 5, 2.5 [AUC 1.00] |

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.0%, 3, 3, 0.8 [AUC 1.00] | 90.1%, 3, 56, 0.0 [AUC 0.99] | 90.4%, 3, 54, 0.0 [AUC 0.98] |
| new (fused_frozen_attn_20261127_fp7) | 98.8%, 5, 2, 0.5 [AUC 1.00] | 90.3%, 3, 55, 0.0 [AUC 0.99] | 90.9%, 3, 51, 0.0 [AUC 0.99] |

