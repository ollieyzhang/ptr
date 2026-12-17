Large hole A, ResNet18 vision-only. Accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC], whole raw large evaluation episodes 000+001; attention on the blue paint (mean of the 2 queries, every 3rd frame; mask for measuring only).

| Variant | Crop box | Tokens | Result | Attention on paint | Query 1 / 2 | Paint tokens = share of crop |
|---|---|---|---|---|---|---|
| base | (272, 134, 464, 326) | layer3 14x14 tokens (256-d) | 98.9%, 0, 7, 2.0 [AUC 1.00] | 46% (median 38%) | 45% / 48% | 11% |
| l2 | (272, 134, 464, 326) | layer2 28x28 tokens (128-d) | 99.0%, 0, 6, 2.0 [AUC 1.00] | 29% (median 6%) | 30% / 27% | 10% |
| x336 | (272, 134, 464, 326) | layer3 21x21 tokens (256-d) | 97.6%, 2, 13, 5.0 [AUC 1.00] | 44% (median 29%) | 42% / 45% | 10% |
| tight | (301, 177, 421, 297) | layer3 14x14 tokens (256-d) | 99.2%, 1, 4, 2.0 [AUC 1.00] | 60% (median 94%) | 59% / 62% | 25% |
