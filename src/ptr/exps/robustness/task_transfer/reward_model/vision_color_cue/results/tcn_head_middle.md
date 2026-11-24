middle object, ResNet18, evaluation episodes episode_000, episode_001 (whole raw episodes), threshold 0.85, seed 42, 50 epochs. Cell: accuracy, FP frames, FN frames, onset lag in frames [AUC].
Always-"no" baseline accuracy: hole A 79.9%, hole B 82.3%, whole task 87.0%.

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| 5-tick TCN head (frozen attention) | 99.3%, 6, 0, 0.0 [AUC 1.00] | 94.6%, 0, 44, 2.5* [AUC 0.98] | 99.6%, 0, 3, 1.5 [AUC 1.00] |
| StatefulGRU, vision-only (reward model) | 98.2%, 15, 0, 0.0 [AUC 1.00] | 98.4%, 0, 13, 4.0 [AUC 1.00] | 99.3%, 2, 4, 2.0 [AUC 1.00] |
