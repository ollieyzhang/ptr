# Original reward model (trained on the 8 base demos of episodes/training only) on the new demo

Model: `data/place_middle_cam/runs/vision_ft_gru_w1_20261022_190738` (Vision + F/T, 3 cameras; relative pose as the run was trained).

| model | max P (A / B) | first P>=0.85 (A / B) | frames min(A,B)>=0.85 | success-held frames |
|---|---|---|---|---|
| ORIGINAL model WITH relative pose (trained on episodes/training only) | 0.08 / 0.13 | never / never | 0 | 0 |
| F/T-only (reference) | 1.00 / 1.00 | 0.42 / 0.81 | 24 | 20 |
