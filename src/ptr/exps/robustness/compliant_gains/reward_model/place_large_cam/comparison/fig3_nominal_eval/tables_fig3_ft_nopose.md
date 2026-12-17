**Fig 3 ft_nopose: F/T sensor model with vs without relative pose (GRU), place_large_cam, evaluation_teleop_training2 -- over the contact-clip frames**
| Model | Accuracy @0.85 | MAE vs GT | False-positive frames | False-negative frames | Lag in frames (onset / offset) | Noise: mean abs frame-to-frame change | Noise: threshold flips per 100 steady frames |
|---|---|---|---|---|---|---|---|
| F/T, with pose (pose+twist+F/T) | 96.0% | 0.175 | 5 | 17 | 5.5 / 0.0 | 0.020 | 2.1 |
| F/T, no pose (twist+F/T) | 84.2% | 0.170 | 67 | 20 | 4.0 / 0.5 | 0.014 | 1.9 |
