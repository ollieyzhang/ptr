SigLIP2 base zero-shot (no training, no detector). Prompt pair: 'a metal peg inserted through the <color> painted hole' vs 'an empty <color> painted hole with nothing inserted'. AUC = threshold-free ranking of frames with label 1 above label 0 (0.5 = chance); at 0.5: accuracy, FP frames, FN frames. Episodes 000+001 pooled, all frames.

| Object | Hole (colour, camera) | Variant | AUC | Acc / FP / FN at 0.5 | Label-1 frames |
|---|---|---|---|---|---|
| large | A (blue, rgb_left_wrist) | tiles-max | 0.62 | 16.3% / 517 / 0 | 101 of 618 |
| large | A (blue, rgb_left_wrist) | whole | 0.46 | 16.3% / 517 / 0 | 101 of 618 |
| large | B (red, rgb) | tiles-max | 0.31 | 23.1% / 475 / 0 | 143 of 618 |
| large | B (red, rgb) | whole | 0.80 | 23.1% / 475 / 0 | 143 of 618 |
| middle | A (blue, rgb_left_wrist) | tiles-max | 0.31 | 20.4% / 649 / 0 | 164 of 815 |
| middle | A (blue, rgb_left_wrist) | whole | 0.35 | 20.4% / 649 / 0 | 164 of 815 |
| middle | B (red, rgb) | tiles-max | 0.66 | 17.7% / 671 / 0 | 144 of 815 |
| middle | B (red, rgb) | whole | 0.61 | 17.7% / 671 / 0 | 144 of 815 |
| middle | B (red, rgb_right_wrist) | tiles-max | 0.45 | 17.9% / 669 / 0 | 144 of 815 |
| middle | B (red, rgb_right_wrist) | whole | 0.86 | 17.9% / 669 / 0 | 144 of 815 |
