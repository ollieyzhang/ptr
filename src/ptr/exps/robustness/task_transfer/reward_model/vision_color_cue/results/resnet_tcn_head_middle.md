middle object, ResNet18 global-average feature, evaluation episodes episode_000, episode_001 (whole raw episodes), threshold 0.85, seed 42, 50 epochs. Cell: accuracy, FP frames, FN frames, onset lag in frames [AUC].
Always-"no" baseline accuracy: hole A 79.9%, hole B 82.3%, whole task 87.0%.

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| 5-tick TCN head (ResNet18 global-average feature, no attention) | 99.3%, 1, 5, 2.0 [AUC 1.00] | 86.1%, 0, 113, 12.5* [AUC 0.96] | 95.2%, 0, 39, 6.0 [AUC 1.00] |
