**1. Error rate of each hole output by label state (all 7 cells pooled; frames in the clips)**

Error = binary output (P >= 0.85) differs from the hole label. The two states where the holes differ (A out, B in / A in, B out) are the ones a 'hole B follows hole A' shortcut gets wrong.

| Hole | Label state | Frames | Vision + F/T, 3 cameras (one model) | Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | Vision, split (A: left wrist, B: head) |
|---|---|---|---|---|---|
| A | A out, B out | 1311 | 1.0% | 0.0% | 0.1% |
| A | A out, B in | 356 | 4.8% | 0.8% | 0.6% |
| A | A in, B out | 216 | 24.5% | 41.7% | 29.2% |
| A | A in, B in | 678 | 4.0% | 10.0% | 6.8% |
| B | A out, B out | 1311 | 0.7% | 0.5% | 0.4% |
| B | A out, B in | 356 | 14.3% | 19.4% | 31.7% |
| B | A in, B out | 216 | 6.5% | 0.0% | 7.4% |
| B | A in, B in | 678 | 5.5% | 13.6% | 8.0% |

**2. Frames where the holes differ in the label (A in B out, or A out B in)**

'Tied' = the model gives the same binary output for both holes (it cannot tell them apart). 'Both right' = both hole outputs match their labels.

| Model | Frames | Tied | Both right |
|---|---|---|---|
| Vision + F/T, 3 cameras (one model) | 572 | 22.2% | 77.1% |
| Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | 572 | 28.3% | 71.7% |
| Vision, split (A: left wrist, B: head) | 572 | 33.6% | 66.3% |

**3. Hole B error rate in the frames where the holes differ, by cell**

| Cell | Frames | Vision + F/T, 3 cameras (one model) | Vision + F/T, split (A: left wrist + F/T, B: head + F/T) | Vision, split (A: left wrist, B: head) |
|---|---|---|---|---|
| demo | 118 | 9.3% | 5.9% | 29.7% |
| wrench2 | 59 | 15.3% | 3.4% | 1.7% |
| pose16 | 81 | 9.9% | 27.2% | 28.4% |
| wrench2pose16 | 112 | 20.5% | 31.2% | 43.8% |
| trans4_8 | 84 | 2.4% | 2.4% | 7.1% |
| trans4_16 | 45 | 8.9% | 0.0% | 22.2% |
| trans16_32 | 73 | 11.0% | 1.4% | 6.8% |
