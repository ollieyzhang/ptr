# Existing no-attention models on the new demo (middle object, no training)

Peaks over the clip; held-min = best min(A,B) held 5 steps; drops = falls below 0.5 after >= 0.85.

| clip | model | max P (A / B) | held-min | first P>=0.85 (A / B) | drops (A / B) |
|---|---|---|---|---|---|
| NEW | Vision+F/T, NO attention (mean+max) | 1.00 / 1.00 | 0.97 | 0.51 / 0.83 | 3 / 1 |
| NEW | Vision+F/T, attention (same recipe) | 1.00 / 1.00 | 1.00 | 0.41 / 0.81 | 3 / 1 |
| NEW | Vision-only, NO attention | 1.00 / 0.00 | 0.00 | 0.69 / never | 1 / 0 |
| NEW | Vision-only, attention | 0.16 / 0.02 | 0.00 | never / never | 0 / 0 |
| NEW | Vision+F/T, NO attention (mean+max), F/T input NEUTRAL | 0.01 / 0.00 | 0.00 | never / never | 0 / 0 |
| NEW | Vision+F/T, attention (same recipe), F/T input NEUTRAL | 0.12 / 0.00 | 0.00 | never / never | 0 / 0 |
| NEW | DEPLOYED fused (frozen attention + F/T GRU) | 1.00 / 0.00 | 0.00 | 0.42 / never | 6 / 0 |
| NEW | F/T-only | 1.00 / 1.00 | 1.00 | 0.42 / 0.81 | 3 / 1 |
| eval 000_seg00 | Vision+F/T, NO attention (mean+max) | 1.00 / 1.00 | 1.00 | 0.28 / 0.43 | 1 / 1 |
| eval 000_seg00 | Vision+F/T, attention (same recipe) | 1.00 / 1.00 | 1.00 | 0.30 / 0.45 | 1 / 1 |
| eval 000_seg00 | Vision-only, NO attention | 1.00 / 1.00 | 0.99 | 0.28 / 0.40 | 1 / 1 |
| eval 000_seg00 | Vision-only, attention | 1.00 / 1.00 | 0.99 | 0.28 / 0.40 | 1 / 1 |
| eval 001_seg00 | Vision+F/T, NO attention (mean+max) | 1.00 / 1.00 | 1.00 | 0.26 / 0.46 | 1 / 1 |
| eval 001_seg00 | Vision+F/T, attention (same recipe) | 1.00 / 1.00 | 1.00 | 0.26 / 0.46 | 1 / 1 |
| eval 001_seg00 | Vision-only, NO attention | 1.00 / 1.00 | 1.00 | 0.26 / 0.46 | 1 / 1 |
| eval 001_seg00 | Vision-only, attention | 1.00 / 0.99 | 0.99 | 0.26 / 0.46 | 1 / 1 |
| eval 002_seg00 | Vision+F/T, NO attention (mean+max) | 1.00 / 0.99 | 0.87 | 0.08 / 0.08 | 0 / 1 |
| eval 002_seg00 | Vision+F/T, attention (same recipe) | 1.00 / 0.11 | 0.01 | 0.08 / never | 0 / 0 |
| eval 002_seg00 | Vision-only, NO attention | 1.00 / 0.99 | 0.98 | 0.02 / 0.02 | 0 / 0 |
| eval 002_seg00 | Vision-only, attention | 1.00 / 0.99 | 0.99 | 0.02 / 0.01 | 0 / 0 |
