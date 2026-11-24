**place_middle_cam models (runs: runs_training_nopose; no relative pose except a pose GRU) on place_middle_cam demos ['episode_000', 'episode_001']; 586 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| Vision one-step MLP | 92.3% (0/45) | 80.9% (17/95) | 83.8% (21/74) |
| Vision 5-step TCN | 73.9% (0/153) | 82.6% (2/100) | 84.6% (3/87) |
| Vision GRU | 82.8% (1/100) | 82.1% (68/37) | 86.2% (64/17) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| Vision one-step MLP | 6.7 / 0.0 | 12.6 / 1.0 | 5.2 / 0.8 |
| Vision 5-step TCN | 9.0 / 0.0 | 25.2 / 0.0 | 8.8 / 0.0 |
| Vision GRU | 17.7 / 0.3 | 19.4 / 1.0 | 1.8 / 1.0 |
