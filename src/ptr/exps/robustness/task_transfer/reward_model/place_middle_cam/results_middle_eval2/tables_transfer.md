**place_middle_cam models (trained on evaluation_teleop2, no relative pose except the pose GRU) on place_middle_cam demos ['episode_000', 'episode_001']; 815 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 79.9% (0/164) | 85.3% (5/115) | 87.0% (0/106) |
| Relative-pose GRU | 99.9% (0/1) | 99.9% (0/1) | 100.0% (0/0) |
| Vision one-step MLP | 100.0% (0/0) | 100.0% (0/0) | 100.0% (0/0) |
| Vision 5-step TCN | 100.0% (0/0) | 100.0% (0/0) | 100.0% (0/0) |
| Vision GRU | 100.0% (0/0) | 100.0% (0/0) | 100.0% (0/0) |
| Vision + F/T GRU | 100.0% (0/0) | 100.0% (0/0) | 100.0% (0/0) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | - / 0.0 (missed 2/0) | 8.7 / 0.0 | - / 0.0 (missed 2/0) |
| Relative-pose GRU | 0.0 / 0.0 | 0.3 / 0.0 | 0.0 / 0.0 |
| Vision one-step MLP | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Vision 5-step TCN | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Vision GRU | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Vision + F/T GRU | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
