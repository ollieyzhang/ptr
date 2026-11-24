# New demo vs old demos (middle object)

New: `data/place_middle_cam/episodes/2026-11-18/dataset/episode_000_seg00_clean_contact.npz`; old: ['episode_000_seg00_clean_contact.npz', 'episode_001_seg00_clean_contact.npz', 'episode_002_seg00_clean_contact.npz', 'episode_000_seg00_clean_contact.npz', 'episode_001_seg00_clean_contact.npz', 'episode_002_seg00_clean_contact.npz'] from `data/place_middle_cam/episodes/evaluation_teleop2/dataset` (old setup, not used in training).

Assumption: the new demo ends inserted. P = last quarter of the clip; held-min = share of steps with min(A,B) >= 0.85.


## 1. Scores

| clip | vision max A | vision max B | vision held-min | F/T max A | F/T max B | F/T held-min | vision mean P(A),P(B) on success steps |
|---|---|---|---|---|---|---|---|
| NEW | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | n/a (no label) |
| eval0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00, 0.91 |
| eval1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00, 0.99 |
| eval2 | 1.00 | 0.12 | 0.05 | 0.37 | 0.19 | 0.17 | 0.93, 0.03 |
| train3 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00, 0.94 |
| train4 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00, 0.99 |
| train5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00, 0.99 |

## 2. Light / colour of the model's crops (whole clip)

| clip | hole | R | G | B | bright | contrast | sat | over-exposed | dark | red | blue |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NEW | A | 136 | 137 | 136 | 142 | 44 | 21 | 5.2% | 0.0% | 0.8% | 0.3% |
| NEW | B | 73 | 74 | 73 | 79 | 27 | 40 | 0.0% | 6.0% | 3.6% | 0.0% |
| eval0 | A | 131 | 134 | 135 | 138 | 50 | 23 | 5.8% | 0.0% | 0.0% | 0.4% |
| eval0 | B | 105 | 104 | 107 | 112 | 40 | 27 | 0.5% | 0.1% | 3.0% | 0.0% |
| eval1 | A | 131 | 134 | 135 | 138 | 49 | 23 | 5.4% | 0.0% | 0.0% | 0.3% |
| eval1 | B | 106 | 106 | 109 | 114 | 41 | 26 | 0.6% | 0.0% | 2.8% | 0.0% |
| eval2 | A | 127 | 129 | 131 | 133 | 54 | 23 | 5.6% | 2.4% | 0.0% | 0.3% |
| eval2 | B | 103 | 103 | 106 | 111 | 43 | 25 | 0.6% | 2.5% | 2.7% | 0.0% |
| train3 | A | 127 | 129 | 130 | 133 | 46 | 22 | 3.9% | 0.0% | 0.0% | 0.3% |
| train3 | B | 107 | 107 | 111 | 115 | 40 | 26 | 0.5% | 0.0% | 2.7% | 0.0% |
| train4 | A | 127 | 128 | 129 | 132 | 46 | 22 | 3.8% | 0.0% | 0.0% | 0.3% |
| train4 | B | 109 | 108 | 112 | 116 | 41 | 26 | 0.6% | 0.0% | 2.7% | 0.0% |
| train5 | A | 127 | 128 | 128 | 132 | 49 | 22 | 4.5% | 0.0% | 0.0% | 0.3% |
| train5 | B | 109 | 109 | 112 | 117 | 42 | 25 | 0.6% | 0.0% | 2.5% | 0.0% |

## 3. TCP pose in the chassis frame at the lowest point of the clip (x y z [m], rx ry rz [rad]) = deepest insertion

| clip | pose at lowest z | mean base-calibration valid |
|---|---|---|
| NEW | [ 0.646 -0.333  0.986 -3.05  -0.016 -1.689] | 1.00 |
| eval0 | [ 0.639 -0.255  0.986 -3.11  -0.022 -1.695] | 1.00 |
| eval1 | [ 0.638 -0.254  0.986 -3.111 -0.016 -1.683] | 1.00 |
| eval2 | [ 0.64  -0.253  0.989 -3.128 -0.019 -1.684] | 0.99 |
| train3 | [ 0.64  -0.254  0.987 -3.08  -0.033 -1.679] | 1.00 |
| train4 | [ 0.585 -0.273  0.984 -3.089 -0.046 -1.511] | 1.00 |
| train5 | [ 0.621 -0.244  0.984 -3.078  0.002 -1.979] | 1.00 |

New minus old mean: [ 0.018 -0.077 -0.001  0.049  0.006  0.016]  (old spread std: [0.02  0.009 0.002 0.018 0.015 0.138]); position shift 79 mm.


## 4. Attribution: colour matching of the crops (rough light change), vision model only (max A / max B / held-min)

| case | max A | max B | held-min |
|---|---|---|---|
| NEW as recorded | 1.00 | 0.00 | 0.00 |
| NEW with old-demo colours | 1.00 | 0.00 | 0.00 |
| eval0 as recorded -> with new-demo colours | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
| eval1 as recorded -> with new-demo colours | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
| eval2 as recorded -> with new-demo colours | 1.00 -> 1.00 | 0.12 -> 0.05 | 0.05 -> 0.03 |
| train3 as recorded -> with new-demo colours | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
| train4 as recorded -> with new-demo colours | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
| train5 as recorded -> with new-demo colours | 1.00 -> 1.00 | 1.00 -> 1.00 | 1.00 -> 1.00 |
