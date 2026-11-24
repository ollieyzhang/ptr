**Per-hole insertion accuracy @0.85 WITHOUT relative pose, whole raw episodes (all 5)**

| Group | Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in acc (FP/FN) |
|---|---|---|---|---|
| baseline | Pose only GRU | 99.0% (0/8) | 98.4% (0/13) | 98.5% (1/11) |
| baseline | Pose + F/T GRU | 99.0% (0/8) | 94.8% (2/40) | 98.6% (0/11) |
| no pose | F/T GRU | 76.5% (30/160) | 87.7% (19/81) | 86.4% (35/75) |
| no pose | Vision one-step MLP | 97.2% (19/4) | 97.8% (1/17) | 96.5% (22/6) |
| no pose | Vision 5-step TCN | 98.5% (8/4) | 95.2% (0/39) | 97.4% (14/7) |
| no pose | Vision GRU | 93.5% (49/4) | 97.2% (4/19) | 92.2% (58/5) |
| no pose | Vision + F/T GRU | 98.9% (8/1) | 96.3% (3/27) | 98.1% (10/5) |
| with pose (ref.) | Vision one-step MLP | 97.0% (19/5) | 97.8% (1/17) | 96.5% (22/6) |
| with pose (ref.) | Vision 5-step TCN | 97.4% (17/4) | 94.0% (0/49) | 96.7% (20/7) |
| with pose (ref.) | Vision GRU | 93.6% (49/3) | 98.1% (1/14) | 93.1% (51/5) |
| with pose (ref.) | Vision + F/T GRU | 99.5% (4/0) | 98.3% (5/9) | 98.6% (7/4) |

Frames per hole: 810. 'Both holes in' = mean over holes >= 0.85 vs both labeled in.
