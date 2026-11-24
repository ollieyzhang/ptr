**Per-hole insertion accuracy @0.85, whole raw episodes (all 5), no color markers**

| Model | Hole A acc | A FP / FN | Hole B acc | B FP / FN | Both holes acc |
|---|---|---|---|---|---|
| F/T per-hole GRU | 98.0% | 10 / 2 | 90.7% | 1 / 54 | 94.3% |
| Vision one-step (MLP) | 96.3% | 19 / 3 | 92.4% | 3 / 42 | 94.3% |
| Vision 5-step TCN | 93.9% | 21 / 15 | 90.3% | 2 / 55 | 92.1% |
| Vision GRU | 90.7% | 55 / 0 | 86.4% | 1 / 79 | 88.6% |
| Vision + F/T GRU | 97.8% | 9 / 4 | 88.6% | 2 / 65 | 93.2% |

Frames: 590 per hole; label positives: hole A 143, hole B 226.

| Episode | Frames | Hole A frames in | Hole B frames in |
|---|---|---|---|
| episode_000 | 83 | 0 | 83 |
| episode_001 | 43 | 42 | 42 |
| episode_002 | 46 | 46 | 0 |
| episode_003 | 247 | 46 | 59 |
| episode_004 | 171 | 9 | 42 |
