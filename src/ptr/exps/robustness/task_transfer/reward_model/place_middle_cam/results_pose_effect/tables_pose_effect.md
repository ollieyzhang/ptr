**Effect of the relative pose on the pure vision models, place_middle_cam: trained on `training`, evaluated on evaluation_teleop2 ['episode_000', 'episode_001'] (815 frames per hole), P >= 0.85. Change = with pose - no pose.**

**Vision one-step MLP**

| Metric | Hole A: no pose | with pose | change | Hole B: no pose | with pose | change | Whole task: no pose | with pose | change |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 95.6 | 94.4 | -1.2 | 89.0 | 87.2 | -1.7 | 93.7 | 91.7 | -2.1 |
| FP frames | 29 | 40 | +11 | 64 | 83 | +19 | 51 | 68 | +17 |
| FN frames | 7 | 6 | -1 | 26 | 21 | -5 | 0 | 0 | +0 |
| Lag onset (frames) | 2.5 | 2.0 | -0.5 | 0.0 | 0.0 | +0.0 | 0.0 | 0.0 | +0.0 |
| Lag offset (frames) | 0.0 | 0.0 | +0.0 | 0.3 | 0.7 | +0.3 | 0.5 | 0.5 | +0.0 |

No missed label edges.

**Vision 5-step TCN**

| Metric | Hole A: no pose | with pose | change | Hole B: no pose | with pose | change | Whole task: no pose | with pose | change |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 97.7 | 98.5 | +0.9 | 93.9 | 92.6 | -1.2 | 98.7 | 98.0 | -0.6 |
| FP frames | 0 | 2 | +2 | 10 | 20 | +10 | 9 | 14 | +5 |
| FN frames | 19 | 10 | -9 | 40 | 40 | +0 | 2 | 2 | +0 |
| Lag onset (frames) | 4.5 | 4.5 | +0.0 | 1.0 | 1.0 | +0.0 | 1.0 | 1.0 | +0.0 |
| Lag offset (frames) | 0.0 | 0.0 | +0.0 | 0.7 | 0.7 | +0.0 | 0.5 | 1.0 | +0.5 |

Missed edges (not in the lag means): no pose B: 1 onset / 0 offset missed; with pose B: 1 onset / 0 offset missed

**Vision GRU**

| Metric | Hole A: no pose | with pose | change | Hole B: no pose | with pose | change | Whole task: no pose | with pose | change |
|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 96.4 | 95.6 | -0.9 | 95.2 | 94.6 | -0.6 | 99.6 | 99.6 | +0.0 |
| FP frames | 0 | 1 | +1 | 2 | 6 | +4 | 2 | 2 | +0 |
| FN frames | 29 | 35 | +6 | 37 | 38 | +1 | 1 | 1 | +0 |
| Lag onset (frames) | 13.0 | 12.0 | -1.0 | 11.7 | 0.0 | -11.7 | 0.5 | 0.5 | +0.0 |
| Lag offset (frames) | 0.0 | 0.5 | +0.5 | 0.0 | 0.3 | +0.3 | 0.5 | 0.5 | +0.0 |

Missed edges (not in the lag means): with pose B: 1 onset / 0 offset missed
