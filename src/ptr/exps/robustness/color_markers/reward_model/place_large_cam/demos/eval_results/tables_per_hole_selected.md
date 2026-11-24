**Per-hole insertion accuracy @0.85, whole raw episodes ['episode_003', 'episode_004'], no color markers**

| Model | Hole A acc | A FP / FN | Hole B acc | B FP / FN | Both holes acc |
|---|---|---|---|---|---|
| F/T per-hole GRU | 97.4% | 9 / 2 | 87.3% | 0 / 53 | 92.3% |
| Vision one-step (MLP) | 95.5% | 18 / 1 | 89.7% | 1 / 42 | 92.6% |
| Vision 5-step TCN | 94.7% | 20 / 2 | 86.6% | 1 / 55 | 90.7% |
| Vision GRU | 88.0% | 50 / 0 | 82.3% | 0 / 74 | 85.2% |
| Vision + F/T GRU | 97.4% | 8 / 3 | 84.4% | 1 / 64 | 90.9% |

Frames: 418 per hole; label positives: hole A 55, hole B 101.

| Episode | Frames | Hole A frames in | Hole B frames in |
|---|---|---|---|
| episode_003 | 247 | 46 | 59 |
| episode_004 | 171 | 9 | 42 |
