Approach-geometry probe: ridge regression from per-frame features to the remaining TCP displacement (mm, 3-D) over the 60 steps before the insertion onset; fit on training episodes, tested on the evaluation episodes. Cell: R^2 (1.0 perfect, 0 = no better than the training-mean prediction) / MAE of the displacement norm in mm. Last row: MAE of predicting the training mean.

| Features | large hole A | large hole B | middle hole A | middle hole B |
|---|---|---|---|---|
| mean of all tokens (no attention) | 0.22 / 17 | 0.69 / 6 | 0.74 / 11 | 0.31 / 12 |
| attended raw SigLIP2 vector | 0.10 / 18 | 0.72 / 6 | 0.71 / 12 | 0.28 / 11 |
| attention output (128-d projections) | 0.03 / 18 | 0.69 / 6 | 0.67 / 13 | 0.24 / 12 |
| GRU hidden state | -0.04 / 20 | -0.20 / 12 | -0.05 / 23 | 0.03 / 13 |
| success probability only | 0.00 / 19 | 0.01 / 11 | -0.00 / 22 | 0.00 / 13 |
| baseline (predict train mean) | 0 / 19 | 0 / 11 | 0 / 22 | 0 / 13 |
| test frames (episodes) | 120 (2) | 118 (2) | 120 (2) | 120 (2) |
