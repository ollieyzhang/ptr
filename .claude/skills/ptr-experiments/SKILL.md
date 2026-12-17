---
name: ptr-experiments
description: Compressed record of the experiments done with ptr (online RL and reward models for the place_small, place_middle_cam and place_large_cam insertion tasks on tzkm0004 and tzkmc0003, plus the simulator imitation-learning study). Use when someone asks for the detailed values: hyper-parameters, controller gains, run set-ups, evaluation results (x/10), reward-model accuracy/FP/FN/lag tables, robustness to gains, grasp pose and color markers, cross-object transfer, pooled classifiers, or what was and was not recorded. Read the reference file for the topic before answering.
---

# ptr experiments: where the numbers are

This skill is a memory of the experiments behind `ptr`, written by Yan before leaving TRI (December 2026). The raw
data, demos, videos and most experiment folders are NOT in the release. These files keep the values that matter.

## How to answer from this skill

1. Open the reference file for the topic (table below). Quote the number with its provenance tag.
2. **Provenance tags.** `[Yan]` = told by Yan, not computed from logs. `[repo]` = read from a file or git at the time.
   `[inferred]` = a reading, not checked. `not recorded` = nothing in the files says.
3. **Small samples.** Every robot evaluation is about 10 trials. Every reward-model number comes from 1 to 3 test
   episodes and one training seed (42). A difference of a few points is noise. Say so when you compare.
4. Never mix tables that use different test windows (see `05_caveats_and_open_items.md`, section "Tables that must not be mixed").
5. If a value is "not recorded", say that. Do not fill it from memory or guess.

## Map

| Question | File |
|---|---|
| Robots, sensors, rates, action/state space, gains, safety layers, SAC/RLPD and Jump-Start hyper-parameters, reset | `reference/01_setup_and_hyperparameters.md` |
| place_small v4 and v9, place_middle v6.1, place_large v2.1: set-up, initial configuration, results (x/10) | `reference/02_online_rl_runs.md` |
| Success classifiers and encoders: architecture, training recipe, accuracy/FP/FN/lag, robustness to gains, grasp pose, markers, transfer, pooling | `reference/03_reward_models.md` |
| Diffusion-policy imitation learning in the Genesis simulator (place part B) | `reference/04_imitation_learning_sim.md` |
| What was not recorded, known pitfalls, open items, which tags and tables not to mix | `reference/05_caveats_and_open_items.md` |

## One-paragraph summary

Three metal parts (small, middle, large) are inserted into jig holes with millimetre clearance by the right arm of a
dual-arm mobile manipulator (magnetic gripper, admittance controller). Online RL (SAC with RLPD, Jump-Start RL guide)
learns from F/T, twist and pose through a frozen TCN contact encoder, with a GRU success classifier as sparse reward and
SpaceMouse takeovers. Without vision: place_small about 9/10 (random start), place_middle 7/10 at the training base and
3/10 after a base move, place_large about 6/10 and 0/10 after a base move. Vision reward models (wrist/head cameras +
frozen attention) are faster and more accurate than F/T alone and robust to gain changes; for grasp-pose shifts the result
is mixed; they fail across objects and degrade without the color markers (hole B of the large part collapses). A pooled
F/T classifier trained on both objects gives the lowest false positives. Imitation learning was run only in simulation.

## Related skill

`ptr-onlinerl` explains how to run the code (set-up, learner/actor/eval, tags). This skill explains what the
experiments found.
