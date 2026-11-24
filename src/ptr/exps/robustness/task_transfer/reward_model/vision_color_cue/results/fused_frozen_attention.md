Vision + F/T with the FROZEN attention module of the vision-only model, against the jointly trained Vision + F/T (attention learned together with F/T) and vision-only. Evaluation episodes 000+001, whole raw episodes. Cell: accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC]. (ResNet18 large hole A: tight crop in the vision-only and frozen-attention rows, the full ROI in the jointly trained row.)

| Encoder | Object | Model | Hole A | Hole B | Whole task |
|---|---|---|---|---|---|
| siglip2 | middle | vision-only | 99.4%, 0, 5, 1.0 [AUC 1.00] | 95.1%, 1, 39, 6.3 [AUC 1.00] | 98.9%, 0, 9, 4.0 [AUC 1.00] |
| siglip2 | middle | jointly trained Vision + F/T | 99.8%, 1, 1, 0.0 [AUC 1.00] | 96.8%, 1, 25, 5.3 [AUC 0.99] | 96.9%, 2, 23, 8.0 [AUC 0.99] |
| siglip2 | middle | **frozen vision-only attention + F/T** | 99.5%, 4, 0, 0.0 [AUC 1.00] | 98.2%, 1, 14, 3.3 [AUC 1.00] | 99.1%, 1, 6, 2.5 [AUC 1.00] |
| siglip2 | large | vision-only | 99.4%, 0, 4, 1.5 [AUC 1.00] | 98.1%, 7, 5, 2.5 [AUC 1.00] | 99.0%, 0, 6, 2.5 [AUC 1.00] |
| siglip2 | large | jointly trained Vision + F/T | 98.4%, 6, 4, 1.0 [AUC 1.00] | 97.2%, 10, 7, 3.0 [AUC 0.99] | 98.9%, 0, 7, 2.5 [AUC 1.00] |
| siglip2 | large | **frozen vision-only attention + F/T** | 98.9%, 2, 5, 2.5 [AUC 1.00] | 97.9%, 9, 4, 1.5 [AUC 1.00] | 98.7%, 2, 6, 2.5 [AUC 1.00] |
| resnet18 | middle | vision-only | 98.2%, 15, 0, 0.0 [AUC 1.00] | 98.4%, 0, 13, 4.0 [AUC 1.00] | 99.3%, 2, 4, 2.0 [AUC 1.00] |
| resnet18 | middle | jointly trained Vision + F/T | 98.3%, 14, 0, 0.0 [AUC 1.00] | 96.6%, 0, 28, 5.7 [AUC 0.99] | 96.9%, 0, 25, 8.0 [AUC 1.00] |
| resnet18 | middle | **frozen vision-only attention + F/T** | 98.0%, 16, 0, 0.0 [AUC 1.00] | 98.4%, 1, 12, 3.3 [AUC 1.00] | 99.0%, 1, 7, 3.0 [AUC 1.00] |
| resnet18 | large | vision-only | 99.2%, 1, 4, 2.0 [AUC 1.00] | 98.7%, 0, 8, 3.5 [AUC 1.00] | 98.5%, 3, 6, 3.0 [AUC 1.00] |
| resnet18 | large | jointly trained Vision + F/T | 98.7%, 0, 8, 1.5 [AUC 1.00] | 96.8%, 13, 7, 2.5 [AUC 1.00] | 98.2%, 0, 11, 3.0 [AUC 1.00] |
| resnet18 | large | **frozen vision-only attention + F/T** | 98.2%, 9, 2, 0.5 [AUC 1.00] | 97.2%, 10, 7, 2.5 [AUC 1.00] | 98.5%, 3, 6, 2.5 [AUC 1.00] |
