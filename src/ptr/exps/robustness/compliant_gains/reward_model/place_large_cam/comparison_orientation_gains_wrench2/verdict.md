Reference cell: demo (2 episodes). robust = for each metric better than the reference or worse by at most the margin; margin = max(|reference episode spread|, floor).

Margin mode fixed; floors: accuracy 5.0 points, FP / FN 3.0 per 100 frames, lag 2.0 frames.

**hole A**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: accuracy, FN, lag | 82.5, 64.7, 5.0 | 0.0, 0.8, 3.0 | 17.5, 34.5, 3.0 | 2.0, 80.0, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | degraded: accuracy, FN, lag | 98.9, 87.6, 5.0 | 0.2, 0.0, 3.0 | 0.9, 12.4, 3.0 | 2.0, 13.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | degraded: accuracy, FN, lag | 97.9, 87.4, 5.0 | 1.8, 0.3, 3.0 | 0.2, 12.4, 3.0 | 0.5, 14.2, 2.0 |

**hole B**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | robust | 87.9, 93.2, 5.0 | 1.4, 2.9, 3.0 | 10.7, 3.9, 3.0 | 3.5, 5.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | robust | 96.4, 96.1, 5.0 | 0.9, 0.3, 3.0 | 2.7, 3.7, 3.0 | 3.5, 2.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 93.4, 95.3, 5.0 | 0.7, 0.0, 3.0 | 5.9, 4.7, 3.0 | 2.5, 2.5, 2.0 |

**whole task**
| Model | Cell | Verdict | accuracy (ref, cell, margin) | FP/100 | FN/100 | lag |
|---|---|---|---|---|---|---|
| F/T (per-hole outputs) | wrench2 | degraded: accuracy, FN | 86.8, 80.0, 5.0 | 0.5, 0.8, 3.0 | 12.8, 19.2, 3.0 | 33.0, 26.5, 2.0 |
| F/T (whole-task output) | wrench2 | degraded: FN, lag | 89.7, 88.4, 5.0 | 7.3, 0.0, 3.0 | 3.0, 11.6, 3.0 | 4.0, 9.5, 2.0 |
| Vision, split (A: left wrist, B: head) | wrench2 | robust | 98.4, 97.6, 5.0 | 0.0, 0.0, 3.0 | 1.6, 2.4, 3.0 | 3.5, 3.0, 2.0 |
| Vision + F/T, 3 cameras | wrench2 | robust | 96.6, 97.9, 5.0 | 2.3, 0.5, 3.0 | 1.1, 1.6, 3.0 | 2.5, 2.5, 2.0 |

