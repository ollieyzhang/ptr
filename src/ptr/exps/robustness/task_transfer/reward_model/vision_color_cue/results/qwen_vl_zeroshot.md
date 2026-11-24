Qwen3-VL-4B-Instruct zero-shot (bf16, RTX 5090; no training, no detector). Question: is a metal peg passing through the <color> painted hole (Yes/No); score = P(Yes) vs P(No). Every 2-th frame of episodes 000+001. Median latency per query 42 ms (p95 60 ms). AUC: 0.5 = chance, 1.0 = perfect.

| Object | Hole (colour, camera) | AUC | Acc / FP / FN at 0.5 | Label-1 frames |
|---|---|---|---|---|
| large | A (blue, rgb_left_wrist) | 0.67 | 83.5% / 1 / 50 | 50 of 310 |
| large | B (red, rgb) | 0.40 | 77.1% / 0 / 71 | 71 of 310 |
| middle | A (blue, rgb_left_wrist) | 0.82 | 79.9% / 0 / 82 | 82 of 408 |
| middle | B (red, rgb) | 0.47 | 82.4% / 0 / 72 | 72 of 408 |
| middle | B (red, rgb_right_wrist) | 0.49 | 82.4% / 0 / 72 | 72 of 408 |
