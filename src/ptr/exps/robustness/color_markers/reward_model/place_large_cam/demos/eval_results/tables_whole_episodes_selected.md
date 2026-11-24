**Whole raw episodes ['episode_003', 'episode_004'] of the no-color-marker demos (all models, one protocol)**
| Model | Accuracy @0.85 | MAE vs GT | False-positive frames | False-negative frames | Lag in frames (onset / offset) | Noise: mean abs frame-to-frame change | Noise: threshold flips per 100 steady frames |
|---|---|---|---|---|---|---|---|
| F/T only | 95.9% | 0.129 | 12 | 5 | 1.5 / 5.0 | 0.010 | 1.0 |
| Vision one-step (MLP, no memory) | 97.4% | 0.074 | 11 | 0 | 0.0 / 3.5 | 0.012 | 0.0 |
| Vision 5-step TCN | 97.8% | 0.099 | 9 | 0 | 0.0 / 3.5 | 0.014 | 0.0 |
| Vision GRU | 96.4% | 0.112 | 5 | 10 | 4.0 / 2.5 | 0.034 | 0.3 |
| Vision + F/T GRU | 97.4% | 0.098 | 7 | 4 | 1.5 / 3.0 | 0.009 | 0.0 |

Per episode (accuracy @0.85 for 'both holes in'; mean label = share of holes in at the end/average):

| Episode | Frames | Mean label | F/T only | Vision one-step (MLP, no memory) | Vision 5-step TCN | Vision GRU | Vision + F/T GRU |
|---|---|---|---|---|---|---|---|
| episode_003 | 247 | 0.21 | 97% | 98% | 98% | 98% | 98% |
| episode_004 | 171 | 0.15 | 95% | 96% | 98% | 94% | 96% |
