**place_middle_cam models (runs: runs_training_nopose; no relative pose except a pose GRU) on place_middle_cam demos ['episode_000', 'episode_001']; 815 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 90.9% (59/15) | 95.8% (5/29) | 93.3% (38/17) |
| Vision one-step MLP | 95.6% (29/7) | 89.0% (64/26) | 93.7% (51/0) |
| Vision 5-step TCN | 97.7% (0/19) | 93.9% (10/40) | 98.7% (9/2) |
| Vision GRU | 96.4% (0/29) | 95.2% (2/37) | 99.6% (2/1) |
| Vision + F/T GRU | 96.9% (0/25) | 95.1% (2/38) | 99.8% (2/0) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | 5.5 / 1.0 | 6.3 / 1.7 | 6.0 / 2.0 |
| Vision one-step MLP | 2.5 / 0.0 | 0.0 / 0.3 | 0.0 / 0.5 |
| Vision 5-step TCN | 4.5 / 0.0 | 1.0 / 0.7 (missed 1/0) | 1.0 / 0.5 |
| Vision GRU | 13.0 / 0.0 | 11.7 / 0.0 | 0.5 / 0.5 |
| Vision + F/T GRU | 10.5 / 0.0 | 0.0 / 0.7 (missed 1/0) | 0.0 / 1.0 |
