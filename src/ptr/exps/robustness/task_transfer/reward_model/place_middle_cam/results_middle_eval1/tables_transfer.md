**place_middle_cam models (trained on evaluation_teleop2, no relative pose except the pose GRU) on place_middle_cam demos ['episode_000', 'episode_002']; 1126 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 55.2% (0/504) | 67.4% (0/367) | 66.8% (0/374) |
| Relative-pose GRU | 92.5% (5/79) | 66.8% (0/374) | 66.8% (0/374) |
| Vision one-step MLP | 90.6% (73/33) | 96.9% (2/33) | 97.2% (4/28) |
| Vision 5-step TCN | 91.5% (48/48) | 95.6% (0/50) | 96.7% (1/36) |
| Vision GRU | 87.0% (74/72) | 96.4% (14/26) | 96.4% (12/29) |
| Vision + F/T GRU | 91.4% (25/72) | 97.0% (5/29) | 97.0% (5/29) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | - / 0.0 (missed 2/0) | 101.0 / - | - / - (missed 1/0) |
| Relative-pose GRU | 39.5 / 5.0 | - / - (missed 1/0) | - / - (missed 1/0) |
| Vision one-step MLP | 10.5 / 1.0 | 2.0 / - | 0.0 / - |
| Vision 5-step TCN | 13.5 / 0.0 | 3.0 / - | 2.0 / - |
| Vision GRU | 13.5 / 0.0 | 0.0 / - | 0.0 / - |
| Vision + F/T GRU | 13.5 / 0.0 | 0.0 / - | 0.0 / - |
