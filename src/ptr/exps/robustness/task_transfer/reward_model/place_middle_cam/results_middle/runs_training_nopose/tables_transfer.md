**place_middle_cam models (runs: runs_training_nopose; no relative pose except a pose GRU) on place_middle_cam demos ['episode_000', 'episode_001', 'episode_002', 'episode_003', 'episode_004']; 1069 frames per hole, P >= 0.85**

| Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Whole task acc (FP/FN) |
|---|---|---|---|
| F/T GRU | 76.7% (59/190) | 82.0% (5/187) | 87.3% (38/98) |
| Vision one-step MLP | 87.8% (29/101) | 85.4% (64/92) | 95.2% (51/0) |
| Vision 5-step TCN | 89.4% (0/113) | 88.1% (10/117) | 99.0% (9/2) |
| Vision GRU | 88.2% (0/126) | 92.0% (2/84) | 99.7% (2/1) |
| Vision + F/T GRU | 81.3% (0/200) | 81.5% (2/196) | 92.2% (2/81) |

Lag in frames, onset / offset (mean over the label edges; missed edges in brackets):

| Model | Hole A | Hole B | Whole task |
|---|---|---|---|
| F/T GRU | 5.5 / 0.7 (missed 1/0) | 6.3 / 1.2 (missed 1/0) | 6.0 / 1.3 (missed 1/0) |
| Vision one-step MLP | 1.7 / 0.0 | 0.0 / 0.2 | 0.0 / 0.3 |
| Vision 5-step TCN | 3.0 / 0.0 | 0.7 / 0.5 (missed 1/0) | 0.7 / 0.3 |
| Vision GRU | 9.3 / 0.0 | 8.8 / 0.0 | 0.3 / 0.3 |
| Vision + F/T GRU | 10.5 / 0.0 (missed 1/0) | 0.0 / 0.5 (missed 2/0) | 0.0 / 0.7 (missed 1/0) |
