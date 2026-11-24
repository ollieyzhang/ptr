**Whole raw episodes of the 5 no-color-marker demos (all models, one protocol)**
| Model | Accuracy @0.85 | MAE vs GT | False-positive frames | False-negative frames | Lag in frames (onset / offset) | Noise: mean abs frame-to-frame change | Noise: threshold flips per 100 steady frames |
|---|---|---|---|---|---|---|---|
| F/T only | 95.9% | 0.163 | 19 | 5 | 1.0 / 5.0 | 0.010 | 0.9 |
| Vision one-step (MLP, no memory) | 97.8% | 0.059 | 13 | 0 | 0.0 / 3.5 | 0.015 | 0.4 |
| Vision 5-step TCN | 98.3% | 0.090 | 10 | 0 | 0.0 / 3.5 | 0.022 | 0.0 |
| Vision GRU | 96.1% | 0.094 | 13 | 10 | 2.7 / 2.5 | 0.040 | 2.0 |
| Vision + F/T GRU | 98.0% | 0.073 | 8 | 4 | 1.0 / 3.0 | 0.007 | 0.0 |

Per episode (accuracy @0.85 for 'both holes in'; mean label = share of holes in at the end/average):

| Episode | Frames | Mean label | F/T only | Vision one-step (MLP, no memory) | Vision 5-step TCN | Vision GRU | Vision + F/T GRU |
|---|---|---|---|---|---|---|---|
| episode_000 | 83 | 0.50 | 93% | 100% | 100% | 92% | 100% |
| episode_001 | 43 | 0.98 | 98% | 98% | 98% | 98% | 98% |
| episode_002 | 46 | 0.50 | 100% | 98% | 100% | 100% | 100% |
| episode_003 | 247 | 0.21 | 97% | 98% | 98% | 98% | 98% |
| episode_004 | 171 | 0.15 | 95% | 96% | 98% | 94% | 96% |
