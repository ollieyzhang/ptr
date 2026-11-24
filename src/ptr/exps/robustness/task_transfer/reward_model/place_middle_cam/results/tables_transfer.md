**place_middle_cam models (trained on evaluation_teleop2, no relative pose except the pose GRU) on place_large_cam demos ['episode_000', 'episode_001']; 618 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 83.7% (0/101) | 79.3% (14/114) | 89.8% (0/63) |
| Relative-pose GRU | 83.7% (0/101) | 76.9% (0/143) | 89.8% (0/63) |
| Vision one-step MLP | 78.2% (34/101) | 23.1% (475/0) | 78.6% (69/63) |
| Vision 5-step TCN | 83.5% (1/101) | 24.1% (469/0) | 83.8% (38/62) |
| Vision GRU | 83.7% (0/101) | 23.1% (475/0) | 89.8% (0/63) |
| Vision + F/T GRU | 83.7% (0/101) | 23.1% (475/0) | 89.8% (0/63) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | - / 0.0 (missed 2/0) | 9.5 / 0.0 | - / 0.0 (missed 2/0) |
| Relative-pose GRU | - / 0.0 (missed 2/0) | - / 0.0 (missed 2/0) | - / 0.0 (missed 2/0) |
| Vision one-step MLP | 80.5 / 0.0 | 0.0 / - (missed 0/2) | 57.0 / 0.0 |
| Vision 5-step TCN | - / 0.0 (missed 2/0) | 0.0 / 35.0 (missed 0/1) | 42.5 / 0.0 |
| Vision GRU | - / 0.0 (missed 2/0) | 0.0 / - (missed 0/2) | - / 0.0 (missed 2/0) |
| Vision + F/T GRU | - / 0.0 (missed 2/0) | 0.0 / - (missed 0/2) | - / 0.0 (missed 2/0) |
