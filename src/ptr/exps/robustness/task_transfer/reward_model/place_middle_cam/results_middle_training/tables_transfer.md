**place_middle_cam models (trained on evaluation_teleop2, no relative pose except the pose GRU) on place_middle_cam demos ['episode_000', 'episode_001', 'episode_002', 'episode_003', 'episode_004', 'episode_005', 'episode_006', 'episode_007']; 3271 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 55.2% (0/1467) | 91.4% (45/237) | 86.8% (0/433) |
| Relative-pose GRU | 84.7% (297/205) | 95.4% (56/96) | 95.7% (59/82) |
| Vision one-step MLP | 87.5% (69/341) | 95.5% (67/79) | 95.8% (72/67) |
| Vision 5-step TCN | 84.1% (81/439) | 95.3% (64/91) | 95.8% (69/68) |
| Vision GRU | 84.4% (48/461) | 95.9% (90/45) | 95.6% (103/41) |
| Vision + F/T GRU | 85.8% (67/396) | 92.5% (214/32) | 92.4% (217/31) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | - / 0.0 (missed 10/0) | 1.1 / 0.1 | - / 0.0 (missed 11/0) |
| Relative-pose GRU | 7.0 / 12.7 | 2.5 / 0.0 (missed 0/1) | 1.9 / 0.1 (missed 0/1) |
| Vision one-step MLP | 1.6 / 1.7 | 0.2 / 0.0 (missed 0/1) | 0.2 / 0.0 (missed 0/1) |
| Vision 5-step TCN | 3.8 / 2.2 | 0.5 / 0.0 (missed 0/1) | 0.2 / 0.0 (missed 0/1) |
| Vision GRU | 5.2 / 0.8 | 0.1 / 0.1 (missed 0/1) | 0.0 / 0.2 (missed 0/1) |
| Vision + F/T GRU | 5.2 / 2.0 | 0.0 / 0.5 (missed 0/1) | 0.0 / 0.4 (missed 0/1) |
