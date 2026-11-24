place_middle_cam, compliant-gain robustness. Cells: demo (reference), OrnWrench2. Models trained on the 8 `training` episodes, no relative pose. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset detected, * = some onsets missed).

**whole task**
| Model | demo (reference) | OrnWrench2 |
|---|---|---|
| F/T, per hole | 87.8%, 38, 18, 6.5 | 95.4%, 13, 21, 2.5 |
| Vision, split (A: left wrist, B: head + right wrist) | 99.1%, 1, 3, 1.5 | 79.0%, 3, 152, 11.5* |
| Vision + F/T, 3 cameras | 99.6%, 2, 0, 0.0 | 84.3%, 8, 108, 6.0* |
| Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) | 97.6%, 4, 7, 3.5 | 86.4%, 10, 90, 4.7* |

**hole A**
| Model | demo (reference) | OrnWrench2 |
|---|---|---|
| F/T, per hole | 84.7%, 55, 15, 5.5 | 85.9%, 5, 99, 16.6 |
| Vision, split (A: left wrist, B: head + right wrist) | 97.6%, 2, 9, 4.5 | 90.8%, 1, 67, 12.2 |
| Vision + F/T, 3 cameras | 94.5%, 0, 25, 10.5 | 92.8%, 14, 39, 6.6 |
| Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) | 96.9%, 2, 12, 6.0 | 93.9%, 7, 38, 6.0 |

**hole B**
| Model | demo (reference) | OrnWrench2 |
|---|---|---|
| F/T, per hole | 92.6%, 5, 29, 6.3 | 94.9%, 12, 26, 2.5 |
| Vision, split (A: left wrist, B: head + right wrist) | 91.0%, 0, 41, 1.5* | 78.7%, 2, 155, 11.5* |
| Vision + F/T, 3 cameras | 91.3%, 2, 38, 0.0* | 82.4%, 8, 122, 8.3* |
| Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) | 90.2%, 3, 42, 4.7 | 85.8%, 10, 95, 4.7* |

**Per episode, whole task**
| Cell / episode | frames | F/T, per hole | Vision, split (A: left wrist, B: head + right wrist) | Vision + F/T, 3 cameras | Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) |
|---|---|---|---|---|---|
| OrnWrench2 / episode_000 | 95 | 86.3%, 7, 6, 6.0 | 91.6%, 3, 5, 5.0 | 89.5%, 4, 6, 5.0 | 84.2%, 8, 7, 4.0 |
| OrnWrench2 / episode_001 | 342 | 98.0%, 1, 6, 1.0 | 75.4%, 0, 84, 18.0 | 84.5%, 1, 52, 4.0 | 89.5%, 1, 35, 1.0 |
| OrnWrench2 / episode_002 | 206 | 97.1%, 5, 1, 1.0 | 86.9%, 0, 27, never* | 91.7%, 3, 14, 9.0 | 93.7%, 1, 12, 9.0 |
| OrnWrench2 / episode_003 | 95 | 91.6%, 0, 8, 2.0 | 62.1%, 0, 36, never* | 62.1%, 0, 36, never* | 62.1%, 0, 36, never* |
| demo (reference) / episode_000 | 231 | 77.1%, 37, 16, 12.0 | 99.1%, 0, 2, 2.0 | 99.6%, 1, 0, 0.0 | 96.5%, 3, 5, 5.0 |
| demo (reference) / episode_001 | 227 | 98.7%, 1, 2, 1.0 | 99.1%, 1, 1, 1.0 | 99.6%, 1, 0, 0.0 | 98.7%, 1, 2, 2.0 |

**Per episode, hole A**
| Cell / episode | frames | F/T, per hole | Vision, split (A: left wrist, B: head + right wrist) | Vision + F/T, 3 cameras | Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) |
|---|---|---|---|---|---|
| OrnWrench2 / episode_000 | 95 | 76.8%, 3, 19, 19.0 | 90.5%, 1, 8, 8.0 | 87.4%, 1, 11, 10.0 | 87.4%, 2, 10, 10.0 |
| OrnWrench2 / episode_001 | 342 | 85.7%, 0, 49, 16.5 | 86.3%, 0, 47, 21.0 | 94.2%, 1, 19, 7.5 | 93.9%, 0, 21, 7.0 |
| OrnWrench2 / episode_002 | 206 | 88.3%, 2, 22, 22.0 | 95.6%, 0, 9, 8.0 | 92.2%, 12, 4, 3.0 | 95.1%, 5, 5, 4.0 |
| OrnWrench2 / episode_003 | 95 | 90.5%, 0, 9, 9.0 | 96.8%, 0, 3, 3.0 | 94.7%, 0, 5, 5.0 | 97.9%, 0, 2, 2.0 |
| demo (reference) / episode_000 | 231 | 79.7%, 47, 0, 0.0 | 98.3%, 1, 3, 3.0 | 96.1%, 0, 9, 9.0 | 96.1%, 2, 7, 7.0 |
| demo (reference) / episode_001 | 227 | 89.9%, 8, 15, 11.0 | 96.9%, 1, 6, 6.0 | 93.0%, 0, 16, 12.0 | 97.8%, 0, 5, 5.0 |

**Per episode, hole B**
| Cell / episode | frames | F/T, per hole | Vision, split (A: left wrist, B: head + right wrist) | Vision + F/T, 3 cameras | Vision + F/T, split (A: left wrist + F/T, B: head + right wrist + F/T) |
|---|---|---|---|---|---|
| OrnWrench2 / episode_000 | 95 | 86.3%, 7, 6, 6.0 | 90.5%, 2, 7, 5.0 | 89.5%, 4, 6, 5.0 | 83.2%, 9, 7, 4.0 |
| OrnWrench2 / episode_001 | 342 | 96.8%, 1, 10, 1.0 | 75.1%, 0, 85, 18.0 | 82.5%, 1, 59, 5.0 | 88.6%, 1, 38, 1.0 |
| OrnWrench2 / episode_002 | 206 | 97.6%, 4, 1, 1.0 | 86.9%, 0, 27, never* | 88.3%, 3, 21, 15.0 | 93.2%, 0, 14, 9.0 |
| OrnWrench2 / episode_003 | 95 | 90.5%, 0, 9, 2.0 | 62.1%, 0, 36, never* | 62.1%, 0, 36, never* | 62.1%, 0, 36, never* |
| demo (reference) / episode_000 | 231 | 87.0%, 4, 26, 9.0 | 82.7%, 0, 40, 2.0* | 83.1%, 1, 38, 0.0* | 81.8%, 2, 40, 6.0 |
| demo (reference) / episode_001 | 227 | 98.2%, 1, 3, 1.0 | 99.6%, 0, 1, 1.0 | 99.6%, 1, 0, 0.0 | 98.7%, 1, 2, 2.0 |

