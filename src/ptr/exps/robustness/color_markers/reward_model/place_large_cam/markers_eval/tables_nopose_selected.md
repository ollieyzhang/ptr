**Per-hole insertion accuracy @0.85 WITHOUT relative pose, whole raw episodes ['episode_000', 'episode_001']**

| Group | Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in acc (FP/FN) |
|---|---|---|---|---|
| baseline | Pose only GRU | 98.7% (0/8) | 97.9% (0/13) | 98.1% (1/11) |
| baseline | Pose + F/T GRU | 98.9% (0/7) | 93.4% (2/39) | 98.2% (0/11) |
| no pose | F/T GRU | 87.5% (0/77) | 89.3% (19/47) | 90.5% (3/56) |
| no pose | Vision one-step MLP | 96.3% (19/4) | 97.2% (1/16) | 95.6% (21/6) |
| no pose | Vision 5-step TCN | 98.1% (8/4) | 93.9% (0/38) | 96.8% (13/7) |
| no pose | Vision GRU | 95.1% (26/4) | 96.4% (4/18) | 94.8% (27/5) |
| no pose | Vision + F/T GRU | 98.5% (8/1) | 95.3% (3/26) | 97.6% (10/5) |
| with pose (ref.) | Vision one-step MLP | 96.3% (18/5) | 97.2% (1/16) | 95.8% (20/6) |
| with pose (ref.) | Vision 5-step TCN | 96.6% (17/4) | 92.7% (0/45) | 95.6% (20/7) |
| with pose (ref.) | Vision GRU | 94.3% (32/3) | 97.7% (1/13) | 95.6% (22/5) |
| with pose (ref.) | Vision + F/T GRU | 99.4% (4/0) | 97.9% (5/8) | 98.2% (7/4) |

Frames per hole: 618. 'Both holes in' = mean over holes >= 0.85 vs both labeled in.
