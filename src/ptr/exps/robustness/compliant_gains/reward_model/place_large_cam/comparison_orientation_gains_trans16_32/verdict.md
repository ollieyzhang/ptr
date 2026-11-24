Reference cell: demo (2 episodes). robust = for each metric better than the reference or worse by at most the margin; margin = max(|reference episode spread|, floor).

Margin mode fixed; floors: accuracy 5.0 points, FP / FN 3.0 per 100 frames, lag 2.0 frames.

**hole A**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: accuracy, FN, lag | 82.5, 64.7, 5.0 | 0.0, 0.8, 3.0 | 17.5, 34.5, 3.0 | 2.0, 80.0, 2.0 |
| F/T (per-hole outputs) | pose16 | degraded: FP, lag | 82.5, 85.0, 5.0 | 0.0, 4.4, 3.0 | 17.5, 10.6, 3.0 | 2.0, 7.0, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: accuracy, FN, lag | 82.5, 74.4, 5.0 | 0.0, 0.0, 3.0 | 17.5, 25.6, 3.0 | 2.0, 18.8, 2.0 |
| F/T (per-hole outputs) | trans4_8 | robust | 82.5, 77.9, 5.0 | 0.0, 2.2, 3.0 | 17.5, 19.9, 3.0 | 2.0, 2.0, 2.0 |
| F/T (per-hole outputs) | trans4_16 | degraded: accuracy, FP, FN, lag | 82.5, 62.2, 5.0 | 0.0, 5.1, 3.0 | 17.5, 32.7, 3.0 | 2.0, 13.5, 2.0 |
| F/T (per-hole outputs) | trans16_32 | degraded: accuracy, FN | 82.5, 77.3, 5.0 | 0.0, 0.0, 3.0 | 17.5, 22.7, 3.0 | 2.0, 3.0, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | degraded: accuracy, FN, lag | 98.9, 87.6, 5.0 | 0.2, 0.0, 3.0 | 0.9, 12.4, 3.0 | 2.0, 13.0, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | degraded: FN | 98.9, 94.7, 5.0 | 0.2, 0.9, 3.0 | 0.9, 4.4, 3.0 | 2.0, 2.3, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: FN, lag | 98.9, 94.3, 5.0 | 0.2, 0.0, 3.0 | 0.9, 5.7, 3.0 | 2.0, 5.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | robust | 98.9, 96.6, 5.0 | 0.2, 2.2, 3.0 | 0.9, 1.1, 3.0 | 2.0, 4.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | degraded: accuracy, FN, lag | 98.9, 93.5, 5.0 | 0.2, 0.0, 3.0 | 0.9, 6.5, 3.0 | 2.0, 4.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | robust | 98.9, 97.1, 5.0 | 0.2, 1.0, 3.0 | 0.9, 1.9, 3.0 | 2.0, 2.5, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | degraded: accuracy, FN, lag | 97.9, 87.4, 5.0 | 1.8, 0.3, 3.0 | 0.2, 12.4, 3.0 | 0.5, 14.2, 2.0 |
| Vision + F/T, 3 cameras | pose16 | robust | 97.9, 98.5, 5.0 | 1.8, 0.3, 3.0 | 0.2, 1.2, 3.0 | 0.5, 0.3, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | degraded: FN, lag | 97.9, 94.1, 5.0 | 1.8, 0.2, 3.0 | 0.2, 5.7, 3.0 | 0.5, 5.8, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | degraded: lag | 97.9, 96.1, 5.0 | 1.8, 2.5, 3.0 | 0.2, 1.4, 3.0 | 0.5, 3.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | robust | 97.9, 96.6, 5.0 | 1.8, 1.4, 3.0 | 0.2, 2.0, 3.0 | 0.5, 1.0, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | degraded: FP | 97.9, 94.2, 5.0 | 1.8, 4.9, 3.0 | 0.2, 1.0, 3.0 | 0.5, 1.5, 2.0 |

**hole B**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | robust | 87.9, 93.2, 5.0 | 1.4, 2.9, 3.0 | 10.7, 3.9, 3.0 | 3.5, 5.5, 2.0 |
| F/T (per-hole outputs) | pose16 | robust | 87.9, 85.9, 5.0 | 1.4, 2.6, 3.0 | 10.7, 11.5, 3.0 | 3.5, 3.7, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: lag | 87.9, 87.8, 5.0 | 1.4, 0.5, 3.0 | 10.7, 11.8, 3.0 | 3.5, 10.3, 2.0 |
| F/T (per-hole outputs) | trans4_8 | degraded: accuracy, FN, lag | 87.9, 81.8, 5.0 | 1.4, 0.0, 3.0 | 10.7, 18.2, 3.0 | 3.5, 10.5, 2.0 |
| F/T (per-hole outputs) | trans4_16 | robust | 87.9, 92.9, 5.0 | 1.4, 2.0, 3.0 | 10.7, 5.1, 3.0 | 3.5, 4.0, 2.0 |
| F/T (per-hole outputs) | trans16_32 | robust | 87.9, 90.0, 5.0 | 1.4, 0.3, 3.0 | 10.7, 9.7, 3.0 | 3.5, 3.0, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | robust | 96.4, 96.1, 5.0 | 0.9, 0.3, 3.0 | 2.7, 3.7, 3.0 | 3.5, 2.0, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | degraded: accuracy, FN, lag | 96.4, 89.4, 5.0 | 0.9, 1.5, 3.0 | 2.7, 9.1, 3.0 | 3.5, 6.3, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: accuracy, FP, FN, lag | 96.4, 85.1, 5.0 | 0.9, 4.8, 3.0 | 2.7, 10.2, 3.0 | 3.5, 23.7, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | robust | 96.4, 92.7, 5.0 | 0.9, 3.4, 3.0 | 2.7, 3.9, 3.0 | 3.5, 2.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | degraded: accuracy, FP | 96.4, 77.6, 5.0 | 0.9, 21.1, 3.0 | 2.7, 1.4, 3.0 | 3.5, 0.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | degraded: accuracy, FP, FN | 96.4, 82.5, 5.0 | 0.9, 11.7, 3.0 | 2.7, 5.8, 3.0 | 3.5, 0.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 93.4, 95.3, 5.0 | 0.7, 0.0, 3.0 | 5.9, 4.7, 3.0 | 2.5, 2.5, 2.0 |
| Vision + F/T, 3 cameras | pose16 | degraded: accuracy, FN, lag | 93.4, 85.0, 5.0 | 0.7, 0.0, 3.0 | 5.9, 15.0, 3.0 | 2.5, 9.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | degraded: lag | 93.4, 91.6, 5.0 | 0.7, 0.0, 3.0 | 5.9, 8.4, 3.0 | 2.5, 9.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | degraded: accuracy, FN, lag | 93.4, 60.2, 5.0 | 0.7, 0.0, 3.0 | 5.9, 39.8, 3.0 | 2.5, 18.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | degraded: accuracy, FN | 93.4, 70.7, 5.0 | 0.7, 0.0, 3.0 | 5.9, 29.3, 3.0 | 2.5, 4.5, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | degraded: accuracy, FN | 93.4, 87.1, 5.0 | 0.7, 0.0, 3.0 | 5.9, 12.9, 3.0 | 2.5, 2.0, 2.0 |

**whole task**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: accuracy, FN | 86.8, 80.0, 5.0 | 0.5, 0.8, 3.0 | 12.8, 19.2, 3.0 | 33.0, 26.5, 2.0 |
| F/T (per-hole outputs) | pose16 | degraded: FP | 86.8, 87.9, 5.0 | 0.5, 4.7, 3.0 | 12.8, 7.4, 3.0 | 33.0, 11.0, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: accuracy, FN | 86.8, 80.1, 5.0 | 0.5, 0.7, 3.0 | 12.8, 19.2, 3.0 | 33.0, 14.0, 2.0 |
| F/T (per-hole outputs) | trans4_8 | robust | 86.8, 84.6, 5.0 | 0.5, 1.4, 3.0 | 12.8, 14.0, 3.0 | 33.0, 12.0, 2.0 |
| F/T (per-hole outputs) | trans4_16 | degraded: accuracy, FN | 86.8, 76.2, 5.0 | 0.5, 0.3, 3.0 | 12.8, 23.5, 3.0 | 33.0, 12.5, 2.0 |
| F/T (per-hole outputs) | trans16_32 | robust | 86.8, 90.9, 5.0 | 0.5, 0.3, 3.0 | 12.8, 8.7, 3.0 | 33.0, 8.0, 2.0 |
| F/T (whole-task output) | wrench2 | degraded: FN, lag | 89.7, 88.4, 5.0 | 7.3, 0.0, 3.0 | 3.0, 11.6, 3.0 | 4.0, 9.5, 2.0 |
| F/T (whole-task output) | pose16 | robust | 89.7, 89.4, 5.0 | 7.3, 7.9, 3.0 | 3.0, 2.6, 3.0 | 4.0, 4.5, 2.0 |
| F/T (whole-task output) | wrench2pose16 | degraded: FN, lag | 89.7, 91.4, 5.0 | 7.3, 1.6, 3.0 | 3.0, 7.0, 3.0 | 4.0, 12.5, 2.0 |
| F/T (whole-task output) | trans4_8 | degraded: FN, lag | 89.7, 89.4, 5.0 | 7.3, 0.0, 3.0 | 3.0, 10.6, 3.0 | 4.0, 12.5, 2.0 |
| F/T (whole-task output) | trans4_16 | degraded: accuracy, FN, lag | 89.7, 82.7, 5.0 | 7.3, 0.7, 3.0 | 3.0, 16.7, 3.0 | 4.0, 9.0, 2.0 |
| F/T (whole-task output) | trans16_32 | degraded: FN, lag | 89.7, 92.6, 5.0 | 7.3, 1.0, 3.0 | 3.0, 6.5, 3.0 | 4.0, 6.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | robust | 98.4, 97.6, 5.0 | 0.0, 0.0, 3.0 | 1.6, 2.4, 3.0 | 3.5, 3.0, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | robust | 98.4, 95.3, 5.0 | 0.0, 2.4, 3.0 | 1.6, 2.4, 3.0 | 3.5, 1.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: accuracy, FP, lag | 98.4, 89.6, 5.0 | 0.0, 7.0, 3.0 | 1.6, 3.4, 3.0 | 3.5, 7.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | degraded: FP | 98.4, 95.8, 5.0 | 0.0, 3.4, 3.0 | 1.6, 0.8, 3.0 | 3.5, 1.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | robust | 98.4, 95.2, 5.0 | 0.0, 1.7, 3.0 | 1.6, 3.1, 3.0 | 3.5, 0.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | degraded: accuracy, FP | 98.4, 87.4, 5.0 | 0.0, 12.0, 3.0 | 1.6, 0.6, 3.0 | 3.5, 1.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 96.6, 97.9, 5.0 | 2.3, 0.5, 3.0 | 1.1, 1.6, 3.0 | 2.5, 2.5, 2.0 |
| Vision + F/T, 3 cameras | pose16 | robust | 96.6, 97.4, 5.0 | 2.3, 0.3, 3.0 | 1.1, 2.4, 3.0 | 2.5, 2.5, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | robust | 96.6, 97.5, 5.0 | 2.3, 0.2, 3.0 | 1.1, 2.3, 3.0 | 2.5, 3.5, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | degraded: accuracy, FN, lag | 96.6, 79.0, 5.0 | 2.3, 2.2, 3.0 | 1.1, 18.8, 3.0 | 2.5, 16.5, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | degraded: accuracy, FN | 96.6, 81.3, 5.0 | 2.3, 0.3, 3.0 | 1.1, 18.4, 3.0 | 2.5, 4.5, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | degraded: accuracy, FN | 96.6, 88.7, 5.0 | 2.3, 3.9, 3.0 | 1.1, 7.4, 3.0 | 2.5, 2.0, 2.0 |

