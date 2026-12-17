# Original reward model (trained on the 8 base demos of episodes/training only) on the new demo

Model: `data/place_middle_cam/runs_training_nopose/vision_ft_gru_w1_nopose_20261102_132038` (Vision + F/T, 3 cameras, no pose).

| model | max P (A / B) | first P>=0.85 (A / B) | frames min(A,B)>=0.85 | success-held frames |
|---|---|---|---|---|
| original, trained on `training` | 0.80 / 0.99 | never / 0.83 | 0 | 0 |
| F/T-only (reference) | 1.00 / 1.00 | 0.42 / 0.81 | 24 | 20 |
