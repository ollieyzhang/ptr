**Per-hole insertion accuracy @0.85 WITHOUT relative pose, whole raw episodes (all 5)**

| Group | Model | Hole A acc (FP/FN) | Hole B acc (FP/FN) | Both holes in acc (FP/FN) |
|---|---|---|---|---|
| baseline | Pose only GRU | 97.3% (15/1) | 91.9% (13/35) | 95.9% (24/0) |
| baseline | Pose + F/T GRU | 98.0% (10/2) | 90.7% (1/54) | 97.5% (9/6) |
| no pose | F/T GRU | 86.1% (26/56) | 79.8% (0/119) | 96.6% (7/13) |
| no pose | Vision one-step MLP | 96.3% (20/2) | 91.7% (7/42) | 96.3% (22/0) |
| no pose | Vision 5-step TCN | 95.3% (22/6) | 87.6% (22/51) | 93.4% (39/0) |
| no pose | Vision GRU | 91.0% (53/0) | 88.1% (2/68) | 96.3% (9/13) |
| no pose | Vision + F/T GRU | 96.4% (21/0) | 85.3% (2/85) | 97.1% (5/12) |
| with pose (ref.) | Vision one-step MLP | 96.3% (19/3) | 92.4% (3/42) | 97.8% (13/0) |
| with pose (ref.) | Vision 5-step TCN | 93.9% (21/15) | 90.3% (2/55) | 98.3% (10/0) |
| with pose (ref.) | Vision GRU | 90.7% (55/0) | 86.4% (1/79) | 96.1% (13/10) |
| with pose (ref.) | Vision + F/T GRU | 97.8% (9/4) | 88.6% (2/65) | 98.0% (8/4) |

Frames per hole: 590. 'Both holes in' = mean over holes >= 0.85 vs both labeled in.
