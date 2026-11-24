Reward models with / without the color markers. Whole raw episodes; accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC]; whole task = both holes filled vs mean of the two outputs. markers = evaluation episodes 000+001; no markers = color_markers demos (large episodes 003+004, middle episodes 000+001).

| Object | Model | Condition | Frames | Hole A | Hole B | Whole task |
|---|---|---|---|---|---|---|
| large | **resnet18 frozen vision-only attention + F/T** | markers | 618 | 98.2%, 9, 2, 0.5 [AUC 1.00] | 97.2%, 10, 7, 2.5 [AUC 1.00] | 98.5%, 3, 6, 2.5 [AUC 1.00] |
| large | **resnet18 frozen vision-only attention + F/T** | no markers | 418 | 97.1%, 10, 2, 0.0 [AUC 0.98] | 75.8%, 0, 101, never [AUC 0.97] | 92.1%, 0, 33, never [AUC 0.96] |
| large | **siglip2 frozen vision-only attention + F/T** | markers | 618 | 98.9%, 2, 5, 2.5 [AUC 1.00] | 97.9%, 9, 4, 1.5 [AUC 1.00] | 98.7%, 2, 6, 2.5 [AUC 1.00] |
| large | **siglip2 frozen vision-only attention + F/T** | no markers | 418 | 88.5%, 48, 0, 0.0 [AUC 0.99] | 98.8%, 0, 5, 1.5 [AUC 1.00] | 95.2%, 18, 2, 0.5 [AUC 0.99] |
| large | resnet18 vision-only | markers | 618 | 99.2%, 1, 4, 2.0 [AUC 1.00] | 98.7%, 0, 8, 3.5 [AUC 1.00] | 98.5%, 3, 6, 3.0 [AUC 1.00] |
| large | resnet18 vision-only | no markers | 418 | 93.1%, 16, 13, 0.0 [AUC 0.97] | 75.8%, 0, 101, never [AUC 0.97] | 92.1%, 0, 33, never [AUC 0.93] |
| large | siglip2 vision-only | markers | 618 | 99.4%, 0, 4, 1.5 [AUC 1.00] | 98.1%, 7, 5, 2.5 [AUC 1.00] | 99.0%, 0, 6, 2.5 [AUC 1.00] |
| large | siglip2 vision-only | no markers | 418 | 83.0%, 70, 1, 0.0 [AUC 0.99] | 96.2%, 1, 15, 7.5 [AUC 1.00] | 92.3%, 26, 6, 3.0 [AUC 0.98] |
| large | resnet18 jointly trained Vision + F/T | markers | 618 | 98.5%, 0, 9, 1.5 [AUC 1.00] | 96.8%, 13, 7, 2.5 [AUC 1.00] | 98.1%, 0, 12, 3.0 [AUC 0.99] |
| large | resnet18 jointly trained Vision + F/T | no markers | 418 | 98.6%, 6, 0, 0.0 [AUC 1.00] | 82.5%, 0, 73, 6.0 [AUC 0.94] | 95.0%, 1, 20, 4.0* [AUC 0.98] |
| large | siglip2 jointly trained Vision + F/T | markers | 618 | 98.4%, 6, 4, 1.0 [AUC 1.00] | 97.2%, 10, 7, 3.0 [AUC 0.99] | 98.9%, 0, 7, 2.5 [AUC 1.00] |
| large | siglip2 jointly trained Vision + F/T | no markers | 418 | 84.2%, 66, 0, 0.0 [AUC 0.98] | 99.3%, 2, 1, 0.5 [AUC 1.00] | 92.1%, 33, 0, 0.0 [AUC 0.99] |
| large | F/T only | markers | 618 | 93.4%, 35, 6, 1.5 [AUC 0.98] | 93.5%, 13, 27, 3.0 [AUC 0.95] | 92.4%, 38, 9, 3.0 [AUC 0.98] |
| large | F/T only | no markers | 418 | 94.5%, 23, 0, 0.0 [AUC 1.00] | 99.0%, 2, 2, 0.5 [AUC 1.00] | 97.4%, 11, 0, 0.0 [AUC 1.00] |
| middle | **resnet18 frozen vision-only attention + F/T** | markers | 815 | 98.0%, 16, 0, 0.0 [AUC 1.00] | 98.4%, 1, 12, 3.3 [AUC 1.00] | 99.0%, 1, 7, 3.0 [AUC 1.00] |
| middle | **resnet18 frozen vision-only attention + F/T** | no markers | 586 | 98.1%, 6, 5, 1.0 [AUC 0.99] | 84.6%, 1, 89, 29.4 [AUC 0.95] | 89.2%, 2, 61, 11.8 [AUC 0.98] |
| middle | **siglip2 frozen vision-only attention + F/T** | markers | 815 | 99.5%, 4, 0, 0.0 [AUC 1.00] | 98.2%, 1, 14, 3.3 [AUC 1.00] | 99.1%, 1, 6, 2.5 [AUC 1.00] |
| middle | **siglip2 frozen vision-only attention + F/T** | no markers | 586 | 74.6%, 0, 149, 101.0 [AUC 0.97] | 95.1%, 15, 14, 1.6 [AUC 0.98] | 89.8%, 6, 54, 8.8 [AUC 0.95] |
| middle | resnet18 vision-only | markers | 815 | 98.2%, 15, 0, 0.0 [AUC 1.00] | 98.4%, 0, 13, 4.0 [AUC 1.00] | 99.3%, 2, 4, 2.0 [AUC 1.00] |
| middle | resnet18 vision-only | no markers | 586 | 97.8%, 4, 9, 2.7 [AUC 1.00] | 77.1%, 0, 134, never [AUC 0.81] | 81.1%, 0, 111, never [AUC 0.92] |
| middle | siglip2 vision-only | markers | 815 | 99.4%, 0, 5, 1.0 [AUC 1.00] | 95.1%, 1, 39, 6.3 [AUC 1.00] | 98.9%, 0, 9, 4.0 [AUC 1.00] |
| middle | siglip2 vision-only | no markers | 586 | 74.6%, 0, 149, 30.0 [AUC 0.98] | 87.0%, 58, 18, 1.4 [AUC 0.93] | 87.5%, 16, 57, 9.2 [AUC 0.92] |
| middle | resnet18 jointly trained Vision + F/T | markers | 815 | 98.3%, 14, 0, 0.0 [AUC 1.00] | 96.6%, 0, 28, 5.7 [AUC 0.99] | 96.9%, 0, 25, 8.0 [AUC 1.00] |
| middle | resnet18 jointly trained Vision + F/T | no markers | 586 | 98.6%, 6, 2, 0.3 [AUC 1.00] | 91.5%, 5, 45, 4.4 [AUC 0.95] | 93.5%, 3, 35, 4.2 [AUC 0.97] |
| middle | siglip2 jointly trained Vision + F/T | markers | 815 | 99.8%, 1, 1, 0.0 [AUC 1.00] | 96.8%, 1, 25, 5.3 [AUC 0.99] | 96.9%, 2, 23, 8.0 [AUC 0.99] |
| middle | siglip2 jointly trained Vision + F/T | no markers | 586 | 96.4%, 1, 20, 4.7 [AUC 0.99] | 92.3%, 7, 38, 3.6 [AUC 0.95] | 93.9%, 7, 29, 3.8 [AUC 0.98] |
| middle | F/T only | markers | 815 | 91.5%, 54, 15, 5.5 [AUC 0.97] | 99.5%, 1, 3, 0.3 [AUC 1.00] | 95.7%, 35, 0, 0.0 [AUC 0.99] |
| middle | F/T only | no markers | 586 | 90.4%, 48, 8, 2.3 [AUC 0.94] | 93.9%, 5, 31, 3.6 [AUC 0.96] | 91.6%, 27, 22, 3.5 [AUC 0.97] |
