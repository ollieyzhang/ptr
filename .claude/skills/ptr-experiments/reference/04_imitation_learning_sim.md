# 04. Imitation learning (diffusion policy), simulator only

Status: the pipeline was run **only in the Genesis simulator (place part B), not on the real robot** (caption of Fig. A5).
Tested with vision + proprioception readings for the medium objects in the Genesis simulator by Yuki (README sentence).
Source files in the original repo: `report/images/il/A0` to `A6` (captions and CSV data). Not in the release.

## Set-up
- Task: place part B in Genesis. Right arm holds the metal part on a magnetic tip; jig and base fixed; arm start moved by up to 3 cm and 5 deg before recording; **500 scripted demos at 5 Hz**. Split 400 / 50 / 50 (train / val / test).
- Policy sees the two wrist-camera crops only (left 224x224, right 288x224). Frozen ImageNet ResNet18 (layer3 tokens, 256-d) -> a vision arm -> 256 numbers per camera, stacked over 5 observation steps -> diffusion head (1D U-Net) predicting 16 actions (tip pose relative to the current tip: 3D position + rot6d + gripper), 8 executed.
- Training: 500 epochs, batch 64, lr 1e-4, seed 0 for all setups.
- Closed-loop evaluation, 20 episodes, same scenes, three levels (`sequence_policy_eval.py`):
  - lenient: released, position <= 25 mm, yaw <= 10 deg
  - middle (reported as "success"): released, position <= 3 mm, yaw <= 2 deg
  - strict: middle + rotation <= 5 deg + pin inserted (depth >= -0.3 mm, lateral error <= 1.5 mm)

## Question 1: demo count (A2)
| Policy | n | lenient | middle | strict | pin inserted | median / mean pos error (mm) |
|---|---|---|---|---|---|---|
| 30 demos (older run, state + cameras) | 20 | 18 | 7 | 2 | 6 | 3.45 / 3.48 |
| 400 demos (cameras only, setup b) | 20 | 20 | 8 | 2 | 5 | 3.85 / 4.24 |

Not a clean demo-count test: input (state vs none), training date and demo count differ. A separate 30-demo evaluation of
2026-11-12 (10 episodes, earlier scenario state) gave 0/10 and is not used.

## Question 2: attention (A3)
Four attention set-ups: a = ResNet18 trained, attention trained from scratch; b = frozen ResNet18, attention from scratch;
c = frozen + the reward model's attention kept frozen; d = frozen + the reward model's attention as warm start. Setup c's map
equals the classifier's map (max difference 0.0). The classifier was trained on real-robot images, so on simulator frames it is a transfer test.
Attention shows where the pooler reads, not what the policy uses. (Correlation and overlap numbers are in `A3_attention_maps_data.csv`, not copied here.)

## Question 3: pooling (A4), 20 episodes, epoch 500, seed 0
| Policy | lenient | middle | strict | pin inserted | median / mean pos error (mm) |
|---|---|---|---|---|---|
| a: ResNet18 trained, attention | 20 | 2 | 1 | 6 | 4.0 / 4.47 |
| b: frozen, attention | 20 | 8 | 2 | 5 | 3.85 / 4.24 |
| c: frozen, reward attention frozen | 17 | 3 | 2 | 5 | 3.7 / 3.7 |
| d: frozen, reward attention warm start | 20 | 4 | 2 | 5 | 3.35 / 3.38 |
| Average pooling | 20 | 10 | 8 | 10 | 2.95 / 2.8 |
| Spatial softmax | 20 | 3 | 0 | 5 | 3.85 / 4.04 |
| Fixed position map | 18 | 5 | 1 | 5 | 3.55 / 3.55 |

Plain average pooling scored highest (strict 8/20) but its interval overlaps b, c and d; the fixed map has about 20 times more
trained weights than the attention. Validation error did not rank the policies. One seed per setup: the ranking is not established.

## Other
- An `il_pusht_check` folder (attention and eval scripts on PushT) was a sanity check, untracked in the original repo.
- Real-robot IL is not done. The plan was to compare diffusion policy with online RL (see `05`).
