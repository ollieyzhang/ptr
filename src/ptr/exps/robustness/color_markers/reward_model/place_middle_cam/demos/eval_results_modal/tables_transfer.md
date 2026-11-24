**place_middle_cam models (runs: runs_training_nopose; no relative pose except a pose GRU) on place_middle_cam demos ['episode_000', 'episode_001']; 586 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 83.4% (29/68) | 92.5% (13/31) | 90.1% (35/23) |
| Vision one-step MLP | 92.3% (0/45) | 80.9% (17/95) | 83.8% (21/74) |
| Vision 5-step TCN | 73.9% (0/153) | 82.6% (2/100) | 84.6% (3/87) |
| Vision GRU | 82.8% (1/100) | 82.1% (68/37) | 86.2% (64/17) |
| Vision + F/T GRU | 75.1% (0/146) | 80.9% (2/110) | 85.3% (2/84) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | 12.3 / 0.7 | 5.2 / 2.6 | 5.8 / 3.2 |
| Vision one-step MLP | 6.7 / 0.0 | 12.6 / 1.0 | 5.2 / 0.8 |
| Vision 5-step TCN | 9.0 / 0.0 | 25.2 / 0.0 | 8.8 / 0.0 |
| Vision GRU | 17.7 / 0.3 | 19.4 / 1.0 | 1.8 / 1.0 |
| Vision + F/T GRU | 24.3 / 0.0 | 30.4 / 0.4 | 56.5 / 0.5 |
