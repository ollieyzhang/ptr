# Deployed fused model on the original training demos (episodes/training, no gains / pose conditions)

These clips are in the model's training data (it was trained on training_all_conditions, which contains them), so this is a fit check, not a test.

| clip | frames | labelled filled A / B | hole A acc | hole B acc | success-held frames |
|---|---|---|---|---|---|
| episode_000_seg00_ | 315 | 94 / 47 | 100.0% (FP 0, FN 0) | 99.0% (FP 0, FN 3) | 40 |
| episode_001_seg00_ | 776 | 224 / 91 | 99.2% (FP 5, FN 1) | 99.4% (FP 5, FN 0) | 87 |
| episode_002_seg00_ | 403 | 325 / 79 | 99.0% (FP 1, FN 3) | 98.8% (FP 4, FN 1) | 73 |
| episode_003_seg00_ | 395 | 177 / 27 | 98.5% (FP 3, FN 3) | 99.7% (FP 1, FN 0) | 24 |
| episode_004_seg00_ | 273 | 163 / 71 | 98.5% (FP 0, FN 4) | 96.3% (FP 6, FN 4) | 65 |
| episode_005_seg00_ | 244 | 184 / 42 | 96.7% (FP 2, FN 6) | 100.0% (FP 0, FN 0) | 38 |
| episode_006_seg00_ | 307 | 173 / 44 | 98.4% (FP 5, FN 0) | 99.3% (FP 2, FN 0) | 42 |
| episode_007_seg00_ | 181 | 90 / 32 | 98.3% (FP 0, FN 3) | 100.0% (FP 0, FN 0) | 28 |
| episode_008_seg00_ | 280 | 153 / 90 | 99.6% (FP 0, FN 1) | 99.3% (FP 2, FN 0) | 88 |
| episode_008_seg01_ | 62 | 35 / 0 | 98.4% (FP 0, FN 1) | 100.0% (FP 0, FN 0) | 0 |
| episode_009_seg00_ | 206 | 61 / 27 | 99.5% (FP 0, FN 1) | 99.5% (FP 0, FN 1) | 22 |
| episode_010_seg00_ | 95 | 59 / 36 | 100.0% (FP 0, FN 0) | 100.0% (FP 0, FN 0) | 32 |
| ALL | 3537 | 1738 / 586 | 98.9% (FP 16, FN 23; always-'no' 50.9%) | 99.2% (FP 20, FN 9; always-'no' 83.4%) | |
