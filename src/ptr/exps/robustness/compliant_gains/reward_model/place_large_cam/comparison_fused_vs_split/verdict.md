Reference cell: demo (2 episodes). robust = for each metric better than the reference or worse by at most the margin; margin = max(|reference episode spread|, floor).

Margin mode fixed; floors: accuracy 5.0 points, FP / FN 3.0 per 100 frames, lag 2.0 frames.

**hole A**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: FN, lag | 82.0, 81.3, 5.0 | 3.2, 0.0, 3.0 | 14.8, 18.7, 3.0 | 3.0, 34.0, 2.0 |
| F/T (per-hole outputs) | pose16 | degraded: lag | 82.0, 90.0, 5.0 | 3.2, 3.2, 3.0 | 14.8, 6.8, 3.0 | 3.0, 6.7, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: FN, lag | 82.0, 77.8, 5.0 | 3.2, 0.7, 3.0 | 14.8, 21.5, 3.0 | 3.0, 18.3, 2.0 |
| F/T (per-hole outputs) | trans4_8 | degraded: lag | 82.0, 88.5, 5.0 | 3.2, 2.2, 3.0 | 14.8, 9.2, 3.0 | 3.0, 14.0, 2.0 |
| F/T (per-hole outputs) | trans4_16 | degraded: lag | 82.0, 81.0, 5.0 | 3.2, 2.0, 3.0 | 14.8, 17.0, 3.0 | 3.0, 16.0, 2.0 |
| F/T (per-hole outputs) | trans16_32 | robust | 82.0, 88.0, 5.0 | 3.2, 0.0, 3.0 | 14.8, 12.0, 3.0 | 3.0, 2.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | degraded: accuracy, FN, lag | 98.6, 87.4, 5.0 | 0.0, 0.0, 3.0 | 1.4, 12.6, 3.0 | 2.5, 27.0, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | robust | 98.6, 96.8, 5.0 | 0.0, 0.0, 3.0 | 1.4, 3.2, 3.0 | 2.5, 1.3, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: FN, lag | 98.6, 93.9, 5.0 | 0.0, 0.2, 3.0 | 1.4, 5.9, 3.0 | 2.5, 5.2, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | robust | 98.6, 99.4, 5.0 | 0.0, 0.6, 3.0 | 1.4, 0.0, 3.0 | 2.5, 0.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | degraded: FN | 98.6, 95.6, 5.0 | 0.0, 0.0, 3.0 | 1.4, 4.4, 3.0 | 2.5, 2.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | robust | 98.6, 98.4, 5.0 | 0.0, 0.0, 3.0 | 1.4, 1.6, 3.0 | 2.5, 2.5, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | degraded: accuracy, FN, lag | 99.3, 90.5, 5.0 | 0.2, 0.3, 3.0 | 0.5, 9.2, 3.0 | 0.0, 10.0, 2.0 |
| Vision + F/T, 3 cameras | pose16 | robust | 99.3, 97.9, 5.0 | 0.2, 0.3, 3.0 | 0.5, 1.8, 3.0 | 0.0, 0.3, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | degraded: accuracy, FN, lag | 99.3, 93.9, 5.0 | 0.2, 0.0, 3.0 | 0.5, 6.1, 3.0 | 0.0, 5.8, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | robust | 99.3, 97.2, 5.0 | 0.2, 1.7, 3.0 | 0.5, 1.1, 3.0 | 0.0, 1.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | degraded: FP | 99.3, 94.6, 5.0 | 0.2, 3.7, 3.0 | 0.5, 1.7, 3.0 | 0.0, 0.5, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | degraded: FP | 99.3, 96.4, 5.0 | 0.2, 3.2, 3.0 | 0.5, 0.3, 3.0 | 0.0, 0.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2 | degraded: accuracy, FN, lag | 98.2, 87.1, 5.0 | 0.0, 0.0, 3.0 | 1.8, 12.9, 3.0 | 2.5, 10.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | pose16 | robust | 98.2, 96.8, 5.0 | 0.0, 0.0, 3.0 | 1.8, 3.2, 3.0 | 2.5, 1.7, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2pose16 | degraded: accuracy, FN, lag | 98.2, 87.8, 5.0 | 0.0, 0.0, 3.0 | 1.8, 12.2, 3.0 | 2.5, 10.2, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_8 | robust | 98.2, 98.0, 5.0 | 0.0, 0.8, 3.0 | 1.8, 1.1, 3.0 | 2.5, 4.0, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_16 | degraded: accuracy, FN, lag | 98.2, 91.8, 5.0 | 0.0, 0.0, 3.0 | 1.8, 8.2, 3.0 | 2.5, 7.0, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans16_32 | robust | 98.2, 97.4, 5.0 | 0.0, 0.0, 3.0 | 1.8, 2.6, 3.0 | 2.5, 3.5, 2.0 |

**hole B**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: lag | 94.3, 94.2, 5.0 | 1.6, 1.1, 3.0 | 4.1, 4.7, 3.0 | 4.0, 8.0, 2.0 |
| F/T (per-hole outputs) | pose16 | degraded: FP | 94.3, 90.0, 5.0 | 1.6, 5.3, 3.0 | 4.1, 4.7, 3.0 | 4.0, 3.0, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: accuracy, FN, lag | 94.3, 87.6, 5.0 | 1.6, 2.3, 3.0 | 4.1, 10.2, 3.0 | 4.0, 13.7, 2.0 |
| F/T (per-hole outputs) | trans4_8 | degraded: accuracy, FN, lag | 94.3, 85.7, 5.0 | 1.6, 1.4, 3.0 | 4.1, 12.9, 3.0 | 4.0, 11.0, 2.0 |
| F/T (per-hole outputs) | trans4_16 | robust | 94.3, 96.9, 5.0 | 1.6, 1.0, 3.0 | 4.1, 2.0, 3.0 | 4.0, 2.0, 2.0 |
| F/T (per-hole outputs) | trans16_32 | robust | 94.3, 93.2, 5.0 | 1.6, 1.3, 3.0 | 4.1, 5.5, 3.0 | 4.0, 2.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | degraded: lag | 90.4, 95.5, 5.0 | 0.2, 0.0, 3.0 | 9.3, 4.5, 3.0 | 5.0, 8.0, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | robust | 90.4, 91.5, 5.0 | 0.2, 0.6, 3.0 | 9.3, 7.9, 3.0 | 5.0, 4.7, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: accuracy, FN, lag | 90.4, 84.6, 5.0 | 0.2, 0.0, 3.0 | 9.3, 15.4, 3.0 | 5.0, 17.3, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | robust | 90.4, 96.9, 5.0 | 0.2, 1.1, 3.0 | 9.3, 2.0, 3.0 | 5.0, 2.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | degraded: FP | 90.4, 95.9, 5.0 | 0.2, 3.4, 3.0 | 9.3, 0.7, 3.0 | 5.0, 0.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | robust | 90.4, 97.1, 5.0 | 0.2, 1.3, 3.0 | 9.3, 1.6, 3.0 | 5.0, 2.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 95.7, 96.6, 5.0 | 0.7, 1.6, 3.0 | 3.6, 1.8, 3.0 | 2.5, 1.0, 2.0 |
| Vision + F/T, 3 cameras | pose16 | robust | 95.7, 96.8, 5.0 | 0.7, 0.6, 3.0 | 3.6, 2.6, 3.0 | 2.5, 1.7, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | degraded: lag | 95.7, 93.2, 5.0 | 0.7, 0.5, 3.0 | 3.6, 6.3, 3.0 | 2.5, 8.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | degraded: lag | 95.7, 94.1, 5.0 | 0.7, 0.3, 3.0 | 3.6, 5.6, 3.0 | 2.5, 10.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | robust | 95.7, 96.9, 5.0 | 0.7, 0.7, 3.0 | 3.6, 2.4, 3.0 | 2.5, 2.0, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | robust | 95.7, 97.4, 5.0 | 0.7, 2.3, 3.0 | 3.6, 0.3, 3.0 | 2.5, 0.0, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2 | degraded: lag | 96.6, 95.0, 5.0 | 0.2, 0.0, 3.0 | 3.2, 5.0, 3.0 | 5.0, 8.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | pose16 | degraded: accuracy, FN | 96.6, 90.9, 5.0 | 0.2, 0.3, 3.0 | 3.2, 8.8, 3.0 | 5.0, 4.3, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2pose16 | degraded: accuracy, FN, lag | 96.6, 85.1, 5.0 | 0.2, 0.0, 3.0 | 3.2, 14.9, 3.0 | 5.0, 17.3, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_8 | degraded: lag | 96.6, 94.1, 5.0 | 0.2, 0.8, 3.0 | 3.2, 5.0, 3.0 | 5.0, 9.0, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_16 | robust | 96.6, 98.0, 5.0 | 0.2, 0.3, 3.0 | 3.2, 1.7, 3.0 | 5.0, 2.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans16_32 | robust | 96.6, 96.8, 5.0 | 0.2, 0.3, 3.0 | 3.2, 2.9, 3.0 | 5.0, 4.0, 2.0 |

**whole task**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: lag | 85.2, 92.4, 5.0 | 5.0, 0.0, 3.0 | 9.8, 7.6, 3.0 | 6.0, 10.5, 2.0 |
| F/T (per-hole outputs) | pose16 | robust | 85.2, 94.1, 5.0 | 5.0, 3.5, 3.0 | 9.8, 2.4, 3.0 | 6.0, 4.0, 2.0 |
| F/T (per-hole outputs) | wrench2pose16 | degraded: FN, lag | 85.2, 85.1, 5.0 | 5.0, 1.8, 3.0 | 9.8, 13.1, 3.0 | 6.0, 17.0, 2.0 |
| F/T (per-hole outputs) | trans4_8 | degraded: lag | 85.2, 91.3, 5.0 | 5.0, 1.4, 3.0 | 9.8, 7.3, 3.0 | 6.0, 10.5, 2.0 |
| F/T (per-hole outputs) | trans4_16 | robust | 85.2, 90.8, 5.0 | 5.0, 1.4, 3.0 | 9.8, 7.8, 3.0 | 6.0, 3.0, 2.0 |
| F/T (per-hole outputs) | trans16_32 | robust | 85.2, 96.8, 5.0 | 5.0, 1.0, 3.0 | 9.8, 2.3, 3.0 | 6.0, 2.5, 2.0 |
| F/T (whole-task output) | wrench2 | degraded: lag | 84.1, 92.1, 5.0 | 7.5, 0.8, 3.0 | 8.4, 7.1, 3.0 | 4.0, 7.0, 2.0 |
| F/T (whole-task output) | pose16 | robust | 84.1, 89.4, 5.0 | 7.5, 7.9, 3.0 | 8.4, 2.6, 3.0 | 4.0, 4.5, 2.0 |
| F/T (whole-task output) | wrench2pose16 | degraded: lag | 84.1, 94.1, 5.0 | 7.5, 0.7, 3.0 | 8.4, 5.2, 3.0 | 4.0, 9.0, 2.0 |
| F/T (whole-task output) | trans4_8 | degraded: lag | 84.1, 89.9, 5.0 | 7.5, 2.8, 3.0 | 8.4, 7.3, 3.0 | 4.0, 13.0, 2.0 |
| F/T (whole-task output) | trans4_16 | degraded: FN, lag | 84.1, 83.0, 5.0 | 7.5, 0.3, 3.0 | 8.4, 16.7, 3.0 | 4.0, 9.5, 2.0 |
| F/T (whole-task output) | trans16_32 | robust | 84.1, 93.2, 5.0 | 7.5, 4.5, 3.0 | 8.4, 2.3, 3.0 | 4.0, 3.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | degraded: lag | 97.9, 95.8, 5.0 | 0.0, 0.0, 3.0 | 2.1, 4.2, 3.0 | 4.0, 7.5, 2.0 |
| Vision, split (A: left wrist, B: head) | pose16 | robust | 97.9, 96.8, 5.0 | 0.0, 0.0, 3.0 | 2.1, 3.2, 3.0 | 4.0, 2.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2pose16 | degraded: FN, lag | 97.9, 94.8, 5.0 | 0.0, 0.0, 3.0 | 2.1, 5.2, 3.0 | 4.0, 9.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_8 | robust | 97.9, 97.5, 5.0 | 0.0, 1.7, 3.0 | 2.1, 0.8, 3.0 | 4.0, 1.5, 2.0 |
| Vision, split (A: left wrist, B: head) | trans4_16 | degraded: FP | 97.9, 94.2, 5.0 | 0.0, 3.1, 3.0 | 2.1, 2.7, 3.0 | 4.0, 0.0, 2.0 |
| Vision, split (A: left wrist, B: head) | trans16_32 | robust | 97.9, 97.4, 5.0 | 0.0, 1.3, 3.0 | 2.1, 1.3, 3.0 | 4.0, 2.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 98.2, 97.6, 5.0 | 0.5, 1.1, 3.0 | 1.4, 1.3, 3.0 | 2.0, 1.0, 2.0 |
| Vision + F/T, 3 cameras | pose16 | robust | 98.2, 97.9, 5.0 | 0.5, 0.3, 3.0 | 1.4, 1.8, 3.0 | 2.0, 0.5, 2.0 |
| Vision + F/T, 3 cameras | wrench2pose16 | robust | 98.2, 98.0, 5.0 | 0.5, 0.0, 3.0 | 1.4, 2.0, 3.0 | 2.0, 2.5, 2.0 |
| Vision + F/T, 3 cameras | trans4_8 | degraded: accuracy, FN, lag | 98.2, 92.4, 5.0 | 0.5, 1.7, 3.0 | 1.4, 5.9, 3.0 | 2.0, 9.0, 2.0 |
| Vision + F/T, 3 cameras | trans4_16 | robust | 98.2, 96.6, 5.0 | 0.5, 1.0, 3.0 | 1.4, 2.4, 3.0 | 2.0, 1.5, 2.0 |
| Vision + F/T, 3 cameras | trans16_32 | degraded: FP | 98.2, 94.2, 5.0 | 0.5, 5.5, 3.0 | 1.4, 0.3, 3.0 | 2.0, 0.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2 | degraded: lag | 97.5, 95.0, 5.0 | 0.0, 0.0, 3.0 | 2.5, 5.0, 3.0 | 4.0, 8.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | pose16 | robust | 97.5, 95.9, 5.0 | 0.0, 0.0, 3.0 | 2.5, 4.1, 3.0 | 4.0, 3.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | wrench2pose16 | degraded: accuracy, FN, lag | 97.5, 91.9, 5.0 | 0.0, 0.0, 3.0 | 2.5, 8.1, 3.0 | 4.0, 13.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_8 | degraded: lag | 97.5, 94.4, 5.0 | 0.0, 1.1, 3.0 | 2.5, 4.5, 3.0 | 4.0, 8.0, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans4_16 | robust | 97.5, 94.9, 5.0 | 0.0, 0.0, 3.0 | 2.5, 5.1, 3.0 | 4.0, 2.5, 2.0 |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | trans16_32 | robust | 97.5, 97.7, 5.0 | 0.0, 0.0, 3.0 | 2.5, 2.3, 3.0 | 4.0, 3.5, 2.0 |

