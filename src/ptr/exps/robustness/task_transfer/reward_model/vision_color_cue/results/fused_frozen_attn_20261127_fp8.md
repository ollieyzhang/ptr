### deployed model (fused_frozen_attn)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 98.4%, 0, 2, 2.0 [AUC 1.00] | 96.8%, 0, 4, 3.0 [AUC 1.00] | 98.4%, 0, 2, 2.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 98.2%, 5, 1, 1.0 [AUC 1.00] | 84.6%, 6, 45, 6.2* [AUC 0.89] | 84.6%, 8, 43, 6.2* [AUC 0.92] | trip +9 vs label |
| train_middle_20261127/episode_002 | 87.8%, 0, 34, never [AUC nan] | 83.9%, 0, 45, never [AUC 0.92] | 83.9%, 0, 45, never [AUC 0.85] | none |
| train_middle_20261127_B/episode_000 | 93.4%, 0, 52, never [AUC nan] | 66.4%, 252, 14, 4.7 [AUC 0.76] | 63.3%, 276, 14, 4.3 [AUC 0.77] | trip +10 vs label |
| train_middle_20261127_fp4/episode_006 | 97.7%, 22, 6, 1.7 [AUC 0.99] | 98.8%, 0, 14, 3.3 [AUC 0.99] | 99.1%, 0, 11, 3.0 [AUC 1.00] | trip +10 vs label |
| train_middle_20261127_fp4/episode_007 | 93.1%, 31, 53, 2.2 [AUC 0.98] | 95.2%, 4, 54, 56.2 [AUC 0.97] | 95.5%, 6, 49, 115.4 [AUC 0.98] | trip +564 vs label |
| train_middle_20261127_fp4/episode_008 | 95.4%, 17, 15, 4.0 [AUC 0.99] | 94.4%, 0, 39, 5.0 [AUC 1.00] | 95.9%, 0, 29, 3.7 [AUC 1.00] | trip +6 vs label |
| train_middle_20261127_fp4/episode_009 | 96.0%, 21, 19, 3.0 [AUC 0.99] | 96.1%, 18, 21, 6.3 [AUC 0.97] | 98.0%, 10, 10, 5.0 [AUC 0.99] | trip +16 vs label |

### NEW model (fused_frozen_attn_20261127_fp8)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 100.0%, 0, 0, 0.0 [AUC 1.00] | 100.0%, 0, 0, 0.0 [AUC 1.00] | 100.0%, 0, 0, 0.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 99.7%, 0, 1, 1.0 [AUC 1.00] | 93.1%, 0, 23, 5.5 [AUC 0.99] | 95.8%, 1, 13, 5.3 [AUC 0.99] | trip +5 vs label |
| train_middle_20261127/episode_002 | 99.3%, 0, 2, never [AUC nan] | 87.1%, 0, 36, 11.7* [AUC 1.00] | 90.7%, 0, 26, 4.3* [AUC 1.00] | none |
| train_middle_20261127_B/episode_000 | 100.0%, 0, 0, never [AUC nan] | 97.5%, 16, 4, 1.3 [AUC 0.97] | 94.8%, 37, 4, 1.3 [AUC 0.97] | trip +4 vs label |
| train_middle_20261127_fp4/episode_006 | 99.6%, 0, 5, 1.3 [AUC 1.00] | 99.6%, 0, 5, 1.7 [AUC 1.00] | 99.8%, 0, 3, 1.0 [AUC 1.00] | trip +5 vs label |
| train_middle_20261127_fp4/episode_007 | 99.2%, 3, 7, 0.8 [AUC 1.00] | 99.2%, 1, 9, 126.8 [AUC 1.00] | 99.3%, 1, 8, 126.8 [AUC 1.00] | trip +564 vs label |
| train_middle_20261127_fp4/episode_008 | 99.4%, 0, 4, 0.5 [AUC 1.00] | 99.6%, 0, 3, 0.7 [AUC 1.00] | 99.9%, 0, 1, 0.3 [AUC 1.00] | trip +5 vs label |
| train_middle_20261127_fp4/episode_009 | 98.9%, 7, 4, 2.0 [AUC 1.00] | 97.4%, 10, 16, 3.0 [AUC 0.99] | 98.4%, 8, 8, 1.5 [AUC 0.99] | trip +13 vs label |

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.7%, 2, 9, 2.3 [AUC 1.00] | 99.3%, 1, 5, 2.0 [AUC 1.00] |
| new (fused_frozen_attn_20261127_fp8) | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.5%, 3, 9, 2.3 [AUC 1.00] | 99.0%, 2, 6, 2.5 [AUC 1.00] |

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.0%, 3, 3, 0.8 [AUC 1.00] | 90.1%, 3, 56, 0.0 [AUC 0.99] | 90.4%, 3, 54, 0.0 [AUC 0.98] |
| new (fused_frozen_attn_20261127_fp8) | 97.5%, 12, 3, 0.8 [AUC 1.00] | 90.9%, 5, 49, 0.0 [AUC 0.99] | 90.9%, 6, 48, 0.0 [AUC 0.99] |

