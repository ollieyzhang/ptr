### deployed model (fused_frozen_attn)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 98.4%, 0, 2, 2.0 [AUC 1.00] | 96.8%, 0, 4, 3.0 [AUC 1.00] | 98.4%, 0, 2, 2.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 98.2%, 5, 1, 1.0 [AUC 1.00] | 84.6%, 6, 45, 6.2* [AUC 0.89] | 84.6%, 8, 43, 6.2* [AUC 0.92] | trip +9 vs label |
| train_middle_20261127/episode_002 | 87.8%, 0, 34, never [AUC nan] | 83.9%, 0, 45, never [AUC 0.92] | 83.9%, 0, 45, never [AUC 0.85] | none |

### NEW model (fused_frozen_attn_20261127)

| Episode | Hole A | Hole B | Whole task | Live rule |
|---|---|---|---|---|
| train_middle_20261127/episode_000 | 99.2%, 0, 1, 1.0 [AUC 1.00] | 99.2%, 0, 1, 0.0 [AUC 1.00] | 100.0%, 0, 0, 0.0 [AUC 1.00] | trip +4 vs label |
| train_middle_20261127/episode_001 | 100.0%, 0, 0, 0.0 [AUC 1.00] | 94.9%, 1, 16, 5.1 [AUC 0.99] | 96.7%, 1, 10, 5.0 [AUC 0.99] | trip +5 vs label |
| train_middle_20261127/episode_002 | 98.6%, 0, 4, never [AUC nan] | 90.3%, 0, 27, 10.9 [AUC 1.00] | 91.0%, 0, 25, 9.3 [AUC 1.00] | trip +39 vs label |

### Held-out: old jig (evaluation_teleop2)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.5%, 3, 1, 0.0 [AUC 1.00] | 98.7%, 2, 9, 2.3 [AUC 1.00] | 99.3%, 1, 5, 2.0 [AUC 1.00] |
| new (fused_frozen_attn_20261127) | 99.5%, 4, 0, 0.0 [AUC 1.00] | 98.9%, 1, 8, 2.0 [AUC 1.00] | 99.1%, 2, 5, 2.0 [AUC 1.00] |

### Held-out: new jig (evaluation_newjig)

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| deployed | 99.0%, 3, 3, 0.8 [AUC 1.00] | 90.1%, 3, 56, 0.0 [AUC 0.99] | 90.4%, 3, 54, 0.0 [AUC 0.98] |
| new (fused_frozen_attn_20261127) | 96.1%, 19, 4, 1.0 [AUC 1.00] | 91.4%, 4, 47, 0.2 [AUC 0.98] | 91.8%, 4, 45, 0.0 [AUC 0.99] |

