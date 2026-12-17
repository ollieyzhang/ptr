**Per-hole insertion accuracy @0.85 WITHOUT relative pose, whole raw episodes ['episode_003', 'episode_004']**

| Group | Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in acc (FP/FN) |
|---|---|---|---|---|
| baseline | Pose only GRU | 96.4% (14/1) | 89.0% (12/34) | 94.5% (23/0) |
| baseline | Pose + F/T GRU | 97.4% (9/2) | 87.3% (0/53) | 96.7% (8/6) |
| no pose | F/T GRU | 92.3% (26/6) | 91.6% (0/35) | 95.9% (7/10) |
| no pose | Vision one-step MLP | 95.2% (19/1) | 89.7% (1/42) | 96.9% (13/0) |
| no pose | Vision 5-step TCN | 94.5% (21/2) | 87.6% (1/51) | 97.1% (12/0) |
| no pose | Vision GRU | 87.6% (52/0) | 84.9% (1/62) | 95.9% (8/9) |
| no pose | Vision + F/T GRU | 95.2% (20/0) | 80.6% (1/80) | 96.2% (4/12) |
| with pose (ref.) | Vision one-step MLP | 95.5% (18/1) | 89.7% (1/42) | 97.4% (11/0) |
| with pose (ref.) | Vision 5-step TCN | 94.7% (20/2) | 86.6% (1/55) | 97.8% (9/0) |
| with pose (ref.) | Vision GRU | 88.0% (50/0) | 82.3% (0/74) | 96.4% (5/10) |
| with pose (ref.) | Vision + F/T GRU | 97.4% (8/3) | 84.4% (1/64) | 97.4% (7/4) |

Frames per hole: 418. 'Both holes in' = mean over holes >= 0.85 vs both labeled in.
