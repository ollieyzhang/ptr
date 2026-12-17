**Table 2 -- input modality (fig 2; all GRU), place_large_cam**
| Model | Accuracy @0.85 | MAE vs GT | False-positive frames | False-negative frames | Lag in frames (onset / offset) | Noise: mean abs frame-to-frame change | Noise: threshold flips per 100 steady frames |
|---|---|---|---|---|---|---|---|
| F/T only (pose+twist+F/T) | 93.2% | 0.203 | 17 | 5 | 1.5 / 5.0 | 0.012 | 0.9 |
| Pose + vision [GRU] | 93.2% | 0.151 | 12 | 10 | 4.0 / 2.5 | 0.072 | 4.2 |
| Pose + vision + F/T [GRU] | 96.6% | 0.117 | 7 | 4 | 1.5 / 3.0 | 0.015 | 0.0 |
