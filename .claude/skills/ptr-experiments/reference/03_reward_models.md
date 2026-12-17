# 03. Success classifiers (reward models) and their experiments

Metric per cell: accuracy, FP frames, FN frames, onset lag in frames (5 Hz). Whole task = mean (or min) of hole outputs
>= 0.85. All numbers: 1 to 3 test episodes, one seed (42). "Unshifted" = the moving test episodes 000-001 of
`evaluation_teleop_training2` (large) at the demo gains, markers on, unshifted grasp.

## Models

| Model | Inputs | Outputs |
|---|---|---|
| F/T (StatefulGRU) | twist + F/T | whole task, or one per hole (A, B) |
| Vision, split | A: left wrist, B: head (large) | one per hole, two models |
| Vision + F/T, split | A: left wrist + F/T, B: head + F/T | one per hole, two models |
| Vision + F/T, 3 cameras | head + both wrists + F/T | one per hole, one model |

Success = P >= 0.85 for 5 steps in a row, first 1 s masked (place_small RL runs used 0.8). Vision models use a frozen
ImageNet ResNet18 (or SigLIP2 variant) with attention pooling; the deployed model is ResNet18 with frozen attention.

### Hyper-parameters
| | F/T only (pooled and place_small have the same recipe) | Vision + F/T (one model per hole) |
|---|---|---|
| Rate / scaling | 5 Hz; z-score, clipped +-10 | same |
| GRU | 1 layer, hidden 256, input Linear 36 -> 256 | see code (`vision_ft_attn_gru.py`) |
| Head | Linear 256->256, ReLU, Dropout 0.2, Linear 256->1 | |
| Output | sigmoid; EMA alpha 0.3 at inference | sigmoid per hole |
| Loss | BCE, pos_weight n_neg/n_pos, label smoothing 0.01 | BCE on the hole label |
| Optimizer | AdamW lr 2e-3, wd 4e-4, cosine to 1e-6; 80 epochs, 1 episode/batch, clip 2.0 | AdamW lr 1e-3, wd 1e-2, cosine; 50 epochs, clip 1.0 |
| Augmentation | none | token copies (3 for hole A, 2 for hole B), random shift +-1 token |
| Crops (medium) | n/a | A: left wrist 192x192 -> 224x224; B: right wrist 220x292 -> 288x224 |
| Data | 25 clips: 17 large, 8 medium | `training_all_conditions` clean-contact episodes of the object |
| Parameters | 476,575 | 231,847 per hole (50,176 frozen attention) |
| Run time | n/a | about 20 ms per step for both holes, 4 CPU threads |

Released classifiers: `data/success_classifier/{place_small, place_middle_cam, place_large_cam, place_middle_large}`;
`place_middle_large` is the pooled F/T model. Released encoders: `data/contact_encoder/{place_small, place_middle_cam, place_large_cam}`.
place_small uses the v9 encoder (5 ticks, frozen).

## 6.1 Responsiveness (unshifted, whole task)
| Large | Accuracy | FP | FN | Lag |
|---|---|---|---|---|
| F/T (per hole) | 85.2% | 22 | 43 | 6.0 |
| Vision (split) | 97.9% | 0 | 9 | 4.0 |
| Vision + F/T (split) | 97.5% | 0 | 11 | 4.0 |

Middle, unshifted: F/T 73.5% (lag 14.3), vision 94.3% (lag 7.0), V+F/T 88.5% (lag 8.0). Vision on the large object can be
fooled by similar-looking states, which is why F/T is added.

## 6.2 Robustness to compliant gains (place_large_cam, tzkmc0003, teleop speed 0.2)
Translation wrench gain 0.05 in every cell; each cell = 2 teleop demos. Models retrained on `training3` = training2
(11 episodes) + training2.1 (3 episodes with B inserted first), seed 42.

| cell | rot wrench | rot pose/vel | trans pose/vel |
|---|---|---|---|
| demo (reference) | 4 | 4 / 8 | 16 / 16 |
| wrench2 | 2 | 4 / 8 | 16 / 16 |
| pose16 | 4 | 16 / 16 | 16 / 16 |
| wrench2pose16 (robot default) | 2 | 16 / 16 | 16 / 16 |
| trans4_8 | 4 | 4 / 8 | 4 / 8 (zeta 2) |
| trans4_16 | 4 | 4 / 8 | 4 / 16 (zeta 4) |
| trans16_32 | 4 | 4 / 8 | 16 / 32 (zeta 4) |

Whole task (accuracy, FP, FN, lag):

| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T per hole | 85.2%, 22, 43, 6.0 | 92.4%, 0, 29, 10.5 | 94.1%, 12, 8, 4.0 | 85.1%, 8, 58, 17.0 | 91.3%, 5, 26, 10.5 | 90.8%, 4, 23, 3.0 | 96.8%, 3, 7, 2.5 |
| F/T whole task | 84.1%, 33, 37, 4.0 | 92.1%, 3, 27, 7.0 | 89.4%, 27, 9, 4.5 | 94.1%, 3, 23, 9.0 | 89.9%, 10, 26, 13.0 | 83.0%, 1, 49, 9.5 | 93.2%, 14, 7, 3.5 |
| Vision split | 97.9%, 0, 9, 4.0 | 95.8%, 0, 16, 7.5 | 96.8%, 0, 11, 2.5 | 94.8%, 0, 23, 9.5 | 97.5%, 6, 3, 1.5 | 94.2%, 9, 8, 0.0 | 97.4%, 4, 4, 2.0 |
| V+F/T 3 cameras | 98.2%, 2, 6, 2.0 | 97.6%, 4, 5, 1.0 | 97.9%, 1, 6, 0.5 | 98.0%, 0, 9, 2.5 | 92.4%, 6, 21, 9.0 | 96.6%, 3, 7, 1.5 | 94.2%, 17, 1, 0.5 |

- Vision-based models stay at 92 to 98% in every cell; F/T alone is 83 to 97% with more FN and later lag.
- Before retraining on training2 only, V+F/T 3-camera fell to 79.0% (trans4_8) and 81.3% (trans4_16), with 67 and 54 FN frames; split vision had 31 FP at wrench2pose16 and 37 at trans16_32 (hole B, head camera). Retraining with the B-first episodes removed most of it, so robustness depends on training-data coverage (the 3 new episodes were recorded the same day as the test cells).
- **Fused (3 cameras) vs split**, V+F/T, six non-reference cells: mean accuracy 96.1% vs 95.0%; lowest 92.4% vs 91.9%; FP total 31 vs **4**; FN total **49** vs 107; mean lag **2.5** vs 6.6 frames; "robust" cells 4 of 6 vs 3 of 6. Split nearly removes false successes and pays with FN and lag. No sign the 3-camera model copies hole A into hole B after retraining. Fair design test (split pair trained on training2 only) not done.

## 6.3 Robustness to grasp pose (place_large_cam, whole task; models on training2 + training2.1, 14 episodes, no relative pose)
Measured shifts (tzkmc0003, 2026-11-03, chassis_T_right_gripper_tip, mean of 20 samples):

| shift | dx | dy | dz | |d| mm | rot z deg |
|---|---|---|---|---|---|
| large y_shift | +0.3 | -25.1 | +4.8 | 25.5 | +2.35 |
| large xy_shift | +13.9 | -28.9 | +8.2 | 33.1 | -1.21 |
| large z_orn_shift5 | +4.2 | -4.9 | +4.1 | 7.6 | -7.23 (total 7.34) |
| large z_orn_shift12 | +1.5 | -11.0 | +6.6 | 12.9 | -10.18 (total 10.23) |
| middle x_shift | -11.5 | -0.4 | -1.3 | 11.5 | -0.62 (total rot 3.01) |
| middle y_shift | +3.4 | -20.8 | +2.1 | 21.2 | +0.81 |
| middle z_orn_shift5 | 0.0 | -2.3 | -0.1 | 2.3 | -4.59 (total 4.85) |
| middle z_orn_shift12 | -1.5 | -4.8 | -0.8 | 5.1 | -11.57 |

Initial gripper-tip poses: large (0.50459, -0.18678, 0.91983) m, roll/pitch/yaw -177.27/-4.80/-90.09 deg; middle (0.64318, -0.24883, 0.98968) m, -178.84/-1.09/-96.09 deg. Folder names follow the measured dominant axis (the middle "x_shift" was commanded as 2 cm in x but came out mostly along -y). The large xy_shift was measured with the y offset in place (relative to y_shift: +13.6, -3.8 mm). Shifts also carry 4-8 mm z and 1-2 deg tilt. Poses are arm state, not independent object measurements.

Large, whole task: accuracy, FP, FN, lag

| Model | unshifted | y 25.5 mm | xy 33.1 mm | z_orn 7.34 deg | z_orn 10.23 deg | pooled |
|---|---|---|---|---|---|---|
| F/T per hole | 85.2%, 22, 43, 6.0 | 96.3%, 1, 14, 5.0 | 96.4%, 6, 7, 0.5 | 92.4%, 9, 17, 6.5 | 85.1%, 7, 32, 4.5 | 93.2%, 23, 70, 4.1 |
| Vision split | 97.9%, 0, 9, 4.0 | 92.9%, 20, 9, 3.5 | 84.5%, 5, 51, 2.0 | 92.2%, 0, 27, 10.5 | 92.7%, 1, 18, 7.5 | 90.5%, 26, 105, 5.9 |
| V+F/T split | 97.5%, 0, 11, 4.0 | 96.6%, 1, 13, 3.5 | 85.6%, 1, 51, 0.0* | 91.9%, 0, 28, 8.5 | 93.1%, 3, 15, 6.0 | 91.9%, 5, 107, 5.1* |

Pooled per hole (accuracy): hole A F/T 91.5%, vision 94.2%, V+F/T 95.3%; hole B F/T 91.4%, vision 78.7%, V+F/T 79.1%.
Hole B pooled FN: F/T 105, vision 246, V+F/T 286. (* = some onsets missed.) **Reading:** pooled whole-task F/T is higher; vision wins on A and loses on B. Medium: V+F/T best (94.3% vs 90.0% F/T). Vision is clearly better for gains and speed, mixed for grasp pose.

## 6.4 Transfer across objects (unshifted, whole task, F/T vs vision vs V+F/T)
| Trained -> tested | F/T | Vision | V+F/T |
|---|---|---|---|
| large -> large | 85.2% | 97.9% | 97.5% |
| large -> medium | 89.8% | 63.1% | 70.1% |
| medium -> large | 77.2% | 85.6% (never detects) | 85.6% (never detects) |

F/T transfers; vision does not (it outputs "not inserted"). Cross-object tests were stopped after this.

Broad transfer table (success-identification accuracy %, threshold 0.85, held-out episodes 000-001; large 618 frames, medium 815; dagger = at or below the always-"no success" baseline):

| Setting | Baseline | F/T-only | Vision ResNet18 / SigLIP2 | V+F/T ResNet18 / SigLIP2 |
|---|---|---|---|---|
| Same object, medium | 87.0 | 95.7 | 99.3 / 98.9 | 99.4 / 99.3 |
| Same object, large | 89.8 | 92.4 | 98.5 / 99.0 | 98.9 / 98.7 |
| Medium A->B | 82.3 | n/a | 36.1 / 85.4 | 79.0 / 91.9 |
| Medium B->A | 79.9 | n/a | 46.0 / 79.3 | 88.3 / 90.4 |
| Large A->B | 76.9 | n/a | 84.8 / 96.9 | 94.2 / 94.3 |
| Large B->A | 83.7 | n/a | 98.7 / 98.4 | 91.4 / 93.0 |
| Whole L->M | 87.0 | 94.1-94.8 | 92.8 / 55.0 | 95.1 / 87.2 |
| Whole M->L | 89.8 | 85.1-86.2 | 89.8 / 89.8 | 89.8 / 89.8 |
| Hole B L->M | 82.3 | 94.7-96.0 | 98.2 / 63.7 | 98.9 / 92.8 |
| Hole B M->L | 76.9 | 93.5-96.6 | 76.9 / 76.9 | 76.9 / 77.0 |
| Hole A L->M | 79.9 | 90.3-91.4 | 20.1 / 52.0 | 25.6 / 33.4 |
| Hole A M->L | 83.7 | 79.3-83.0 | 83.7 / 85.6 | 71.0 / 83.7 |

## 6.5 F/T classifier: more demos, pooling across objects
All models: F/T GRU, per-hole outputs, no vision, no relative pose. Test: held-out moving episodes 000 and 001 of each
object, whole raw episodes (large 618 frames, 63 success; medium 815 frames, 106 success), threshold 0.85.
Before = base demos (large 14 ep, medium 8). After = + compliant-gain + grasp-pose demos (large 34, medium 31).
Pooled = 65 episodes of both objects, no object input.

| ID | Training set | Result (acc, FP, FN, lag) | FN ratio | FP ratio | Balanced acc. |
|---|---|---|---|---|---|
| **Test on large** (always-negative acc 89.8%) | | | | | |
| L1 | Large 14 | 89.8%, 20, 43, 6.0 | 0.68 | 0.32 | 64.1% |
| L2 | Large 34 | 92.4%, 38, 9, 3.0 | 0.14 | 0.60 | 89.4% |
| L3 | Medium 8 | 86.2%, 82, 3, 1.5 | 0.05 | 1.30 | 90.2% |
| L4 | Medium 31 | 85.1%, 83, 9, 0.5 | 0.14 | 1.32 | 85.4% |
| L5 | Pooled 65 | 96.6%, 0, 21, 3.0 | 0.33 | 0.00 | 83.3% |
| **Test on medium** (always-negative acc 87.0%) | | | | | |
| M1 | Medium 8 | 93.3%, 38, 17, 6.0 | 0.16 | 0.36 | 89.3% |
| M2 | Medium 31 | 95.7%, 35, 0, 0.0 | 0.00 | 0.33 | 97.5% |
| M3 | Large 14 | 94.1%, 33, 15, 7.5 | 0.14 | 0.31 | 90.6% |
| M4 | Large 34 | 94.8%, 38, 4, 1.5 | 0.04 | 0.36 | 95.4% |
| M5 | Pooled 65 | 95.8%, 26, 8, 4.0 | 0.08 | 0.25 | 94.4% |

Per episode (000 | 001): L1 92.6%,0,25,10.0 | 86.5%,20,18,2.0; L2 97.6%,0,8,6.0 | 86.1%,38,1,0.0; L3 95.0%,14,3,3.0 | 75.8%,68,0,0.0;
L4 97.0%,2,8,1.0 | 70.8%,81,1,0.0; L5 97.6%,0,8,4.0 | 95.4%,0,13,2.0; M1 88.2%,37,15,11.0 | 99.2%,1,2,1.0;
M2 92.0%,35,0,0.0 | 100%,0,0,0.0; M3 90.2%,32,11,11.0 | 98.7%,1,4,4.0; M4 91.1%,37,2,1.0 | 99.2%,1,2,2.0;
M5 93.2%,25,5,5.0 | 98.9%,1,3,3.0.

Conclusions:
- C1: more varied demos of the same object cut FN and lag (FN 43->9 and 17->0; lag 6.0->3.0 and 6.0->0.0); FP does not fall. Plain accuracy is weak here (L1 = always-negative accuracy).
- C2: the success signature is largely shared across objects; the pooled model has the lowest FP (0 vs 38 on large, 26 vs 35 on medium). The medium models on large have FP 82-83, almost all in episode 001.
- C3: pooled has consistent per-episode accuracy (lowest 95.4% large, 93.2% medium) but higher FN (21 vs 9; 8 vs 0), at twice the episodes (diversity and data not separated).
- C4: the augmentation benefit transfers one way only (large->medium FN 15->4, lag 7.5->1.5; medium->large no gain).
- Recommendation `[Yan]`: collect varied demos per object and train one pooled F/T classifier with no object input. Unseen-object generalization not tested. Limits: 2 test episodes, one seed, no demo-count curve, no AUC.
- Do not mix with 6.1/6.4 tables (different window and, for medium F/T, a different model).

## Color markers (place_large_cam, whole task)
| Model | Markers | No markers |
|---|---|---|
| F/T per hole | 85.2%, 22, 43, 6.0 | 77.5%, 73, 0, 0.0 |
| Vision split | 97.9%, 0, 9, 4.0 | 91.7%, 2, 25, 4.5 |
| V+F/T split | 97.5%, 0, 11, 4.0 | 90.1%, 1, 31, 7.5 |

Per hole, V+F/T: hole A 98.2% -> 95.4%; **hole B 96.6% -> 48.5%** (167 FN, 0 FP, lag 17.5). Vision split hole A 98.6% -> 84.9% (47 FN, lag 20.0), hole B 90.4% -> 87.0%. F/T hole B 94.3% -> 91.4%.
Without markers hole B depends on contact. Medium without markers: V+F/T 83.5% (94.3% with), vision split 84.9%, F/T 78.4%.
Later frozen-attention models (2026-11-10): same-object 98.5 to 99.1% with markers; without markers large 92.1 to 95.2%, medium 89.2 to 89.8% (ResNet18 medium hole A 98.1%, hole B 84.6%). Say "degrades but still detects" for medium, not "works well".

## New-demo check (middle object, vision with colour cue, 2026-11-18 recording)
New demo `episode_000_seg00_clean_contact` (2026-11-18): vision max A 1.00, max B 0.00, held-min 0.00 (F/T 1.00 everywhere);
old demos eval0, eval1, train3-5 all 1.00; eval2 vision B 0.12. Matching the old demo's colours did not fix it (0.00). The new demo's
deepest TCP pose is 79 mm from the old mean (x +0.018, y -0.077 m); crop B is darker (brightness 79 vs 112-117). A vision model
trained on the old base position failed at a new base position here while F/T did not `[inferred]`; the cause (position, light, or both) was not separated.

## Other measured facts
- place_small compliant-gain study (`compliant_gains/reward_model/place_small`, nominal vs stiff straight-line motion, 7 episodes each, threshold 0.8; the saved summary also has tank/gamma energy metrics, and which detector produced it is not documented): detection rate 0.40 (CI 0.12-0.77) vs 0.67 (0.30-0.90); false-trip rate 0.0 both; step AUROC 0.70 vs 0.73; median detection delay 13.2 s vs 5.3 s; median peak force 7.3 N vs 10.3 N.
- A train/live twist mismatch was found for place_middle (logged twist led real motion by 1-2 ticks; fixed with pose-difference twist). Small and large reward models used the older logged twist unless retrained.
- place_middle_cam eval set: `evaluation_teleop` episode_002 has zero valid mobile-base calibration steps; exclude it from any pose-dependent evaluation.
