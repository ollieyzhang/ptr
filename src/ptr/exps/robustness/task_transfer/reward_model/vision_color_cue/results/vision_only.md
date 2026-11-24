Vision-only (no F/T) models, SigLIP-style structure. Evaluation episodes 000+001, whole raw episodes. Cell: accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC].

| Encoder | Object | Hole A | Hole B | Whole task |
|---|---|---|---|---|
| siglip2 | middle | 99.4%, 0, 5, 1.0 [AUC 1.00] | 95.1%, 1, 39, 6.3 [AUC 1.00] | 98.9%, 0, 9, 4.0 [AUC 1.00] |
| siglip2 | large | 99.4%, 0, 4, 1.5 [AUC 1.00] | 98.1%, 7, 5, 2.5 [AUC 1.00] | 99.0%, 0, 6, 2.5 [AUC 1.00] |
| resnet18 | middle | 98.2%, 15, 0, 0.0 [AUC 1.00] | 98.4%, 0, 13, 4.0 [AUC 1.00] | 99.3%, 2, 4, 2.0 [AUC 1.00] |
| resnet18 | large | 99.2%, 1, 4, 2.0 [AUC 1.00] | 98.7%, 0, 8, 3.5 [AUC 1.00] | 98.5%, 3, 6, 3.0 [AUC 1.00] |

Attention on the painted patch (mean of the 2 queries; mask used for measuring only; middle hole A skipped). ResNet18 large hole A uses the tight 120x120 crop (x 301-421, y 177-297).

| Encoder | Object | Hole | Attention on paint (mean, median) | Query 1 / query 2 | Paint tokens = share of crop |
|---|---|---|---|---|---|
| siglip2 | middle | A | not measured | |  |
| siglip2 | middle | B | 99% (median 100%) | 100% / 98% | 7% |
| siglip2 | large | A | 99% (median 100%) | 99% / 99% | 11% |
| siglip2 | large | B | 69% (median 80%) | 65% / 73% | 23% |
| resnet18 | middle | A | not measured | |  |
| resnet18 | middle | B | 94% (median 99%) | 95% / 93% | 6% |
| resnet18 | large | A | 60% (median 94%) | 59% / 62% | 25% |
| resnet18 | large | B | 83% (median 100%) | 83% / 83% | 24% |
