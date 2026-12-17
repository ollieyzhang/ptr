**Vision-only models on the no-color-marker demos, whole raw episodes, per-hole accuracy @0.85**

| Model | Hole-frames | Accuracy | MAE vs label | FP | FN | Threshold flips per 100 hole-frames |
|---|---|---|---|---|---|---|
| one-step MLP (no memory) | 1180 | 94.3% | 0.061 | 22 | 45 | 2.2 |
| 5-step TCN | 1180 | 92.1% | 0.108 | 23 | 70 | 2.6 |
| GRU (1 frame / tick) | 1180 | 88.6% | 0.144 | 56 | 79 | 3.6 |

Per episode (accuracy; holes inserted at some point = labeled A/B; frames with a hole in):

| Episode | Holes labeled | Frames with a hole in | one-step MLP | 5-step TCN | GRU |
|---|---|---|---|---|---|
| episode_000 | B | 83 | 100% | 100% | 95% |
| episode_001 | AB | 42 | 98% | 98% | 98% |
| episode_002 | A | 46 | 97% | 86% | 100% |
| episode_003 | AB | 81 | 91% | 90% | 87% |
| episode_004 | AB | 42 | 95% | 92% | 82% |
