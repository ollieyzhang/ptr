#!/usr/bin/env python3
"""Tunable PlaceSuccessClassifier + PlaceEnv reset parameters for place_large_cam -- the
tzkmc0003 (3-camera) variant of place_large_config.py, used to compare vision / pose /
F/T reward models. Copied from place_large_config.py; values marked TODO(tzkmc) are still
the tzkm0004 ones and must be re-captured on tzkmc0003.

Single source
of truth.

Scope: PLACE-ONLY tuning, edited directly here rather than exposed as CLI
flags or env/task constructor kwargs -- same convention as pick_config.py
(see that file's module docstring) and 1test_success_reward.py's own doc
("edit those files to change behavior"). Four dataclasses:
  * PlaceRewardConfig -- PlaceSuccessClassifier reward tuning.
  * PlaceResetConfig  -- PlaceEnv's reset-phase-1 contact-clearing step (see
    envs/mmt_online_rl_place_env.py::PlaceEnv._reset_phase1()) -- a design
    specific to place (no other task has this concept), so it lives here
    rather than in the shared MmtEnvConfig. NOTE: as of the arm_move_phases
    reset redesign, _reset_phase1() is no longer called automatically under
    reset_mode="auto" (PlaceEnv.RESET_ARM_MOVE_PHASES's first phase, a
    compliant back-off move, now does that job server-side) -- phase1_mode
    only still matters if you call _reset_phase1() directly (e.g. debugging).
    reset_mode itself is unaffected: "manual" still skips all automation.
  * ContactStateEncoderConfig -- pretrained contact-TCN warm-start/freeze.
  * PlaceActionConfig -- choose the placement policy's 3D/4D/6D action
    contract and tune the environment-owned descent/orientation hold.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PlaceRewardConfig:
    # place_large's own classifier for the NEW grasping pose, trained 2026-10-09 on the
    # 2026-10-07 + 2026-10-09 demonstrations (data/place_large/_staged_datasets/
    # 2026-10-07_2026-10-09) -- retrained because the 2026-10-07-only model
    # (stateful_gru_wrench_enc_20261007_224023) was too conservative. The old grasping
    # pose's classifier (2026-10-05) is archived under
    # data/place_large_grasping_pose_green/runs/stateful_gru_wrench_enc_20261005_115452.
    checkpoint_path: str | None = "data/place_large/runs/stateful_gru_wrench_enc_20261007_224023/model_final.pt"
    device: str = "cpu"                  # torch device; reward is tiny, GPU stays JAX's
    # Whether checkpoint_path's StatefulGRU also takes the chassis-frame EEF
    # pose (target-relative, via PlaceSuccessClassifier's target_pose_fn) as
    # input, alongside the usual twist+wrench -- see insertion_gru.py's
    # use_pose/InsertionGruPredictor.update, classifier_common.py's use_pose
    # docstring, and PlaceSuccessClassifier's target_pose_fn docstring for the
    # full rationale (wrench/twist alone can't tell "truly seated" from
    # "resting against the wrong surface at a similar depth" -- pose can).
    # MUST match checkpoint_path's own config.json (checked in __post_init__
    # below) -- this is the per-task opt-in switch; the checkpoint itself is
    # what actually determines the model's feature set.
    use_pose: bool = False
    # "sparse": reward is 1.0 on the same sustained-success step that ends the
    #   episode (see PlaceSuccessClassifier.is_success()), 0.0 every other step.
    # "dense": reward is the raw per-step P(success) from the StatefulGRU (the
    #   original behavior, kept for comparison/ablation).
    reward_mode: str = "sparse"         # "sparse" | "dense". 2026-11-21: sparse (was dense), as place_middle_cam since 2026-11-18: a dense P(success) reward is wrong when the reward model is noisy
    success_prob_threshold: float = 0.8  # sustained-success P(success) cutoff
    success_window: int = 5              # consecutive steps required (5 = 1s @ 5Hz)
    # Ignore (force to 0.0) the model's output for this long after reset() -- the
    # checkpoint's training data is dominated by resetting/displacement frames
    # rather than genuine placement/insertion frames, so a quiet, just-settled
    # start reads as spuriously high P(success) before real in-episode evidence
    # has had a chance to override that prior. The model still runs and updates
    # its hidden state normally during this window -- only the OUTPUT used for
    # reward/termination is masked -- so it's exactly caught up once the window
    # ends, not restarted. 1.0s matches success_window's own 1s-at-5Hz scale.
    grace_period_seconds: float = 1.0
    # Visualization only (tests/live_success_reward.py's force/torque bars) --
    # matches PlaceEnv's own MAX_FORCE_N/MAX_TORQUE_NM safety-latch thresholds, so
    # "bar full" reads as "at the edge of the safety limit".
    force_max: float = 30.0              # |F| (N) that fills the force bar
    torque_max: float = 6.0              # |T| (N*m) that fills the torque bar

    # Opt-in geometric reward shaping -- blends a position+yaw distance-to-
    # jig-origin term into the classifier's own dense reward (see
    # envs/mmt_online_rl_place_env.py::PlaceDistanceShapedReward for the
    # exact equation/rationale: far from the target, the classifier's own
    # P(success) is close to flat/uninformative, since it's driven by
    # contact/wrench cues that only appear near/at insertion -- a geometric
    # term gives a smooth gradient toward the target well before that).
    # False (default) reproduces today's classifier-only reward exactly --
    # opt in explicitly per run via this flag; the other two fields below are
    # ignored while it's False.
    use_distance_shaping: bool = False
    # w in [0, 1]: reward = (1 - w) * classifier_reward + w * distance_reward.
    # Both terms are bounded in [0, 1], so the combined reward stays in
    # [0, 1] regardless of w -- the overall reward SCALE this run's SAC
    # hyperparameters (discount, etc.) were tuned against is unchanged.
    # w=0 reproduces the classifier-only reward exactly; 0.3 keeps the
    # ground-truth classifier signal dominant (70%) while still giving a
    # meaningful early-training nudge.
    distance_reward_weight: float = 0.3
    # Whether the shaping distance includes z (insertion-axis position
    # error) alongside x/y + yaw, or only x/y + yaw. True by default: z -> 0
    # also acts as a purely kinematic proxy for insertion depth,
    # complementing the classifier's own contact/wrench-based signal for
    # that same axis rather than leaving it uncovered by the shaping term.
    distance_include_z: bool = True

    def __post_init__(self):
        if self.reward_mode not in ("sparse", "dense"):
            raise ValueError(
                f"reward_mode must be sparse|dense, got {self.reward_mode!r}")
        if not 0.0 <= self.distance_reward_weight <= 1.0:
            raise ValueError(
                f"distance_reward_weight must be in [0, 1], got "
                f"{self.distance_reward_weight!r}")
        if self.checkpoint_path is not None:
            config_json_path = Path(self.checkpoint_path).parent / "config.json"
            if config_json_path.exists():
                ckpt_use_pose = bool(
                    json.loads(config_json_path.read_text())["data"]["features"]
                    .get("use_pose", False))
                if ckpt_use_pose != self.use_pose:
                    raise ValueError(
                        f"use_pose={self.use_pose} does not match "
                        f"{self.checkpoint_path}'s own config.json "
                        f"(use_pose={ckpt_use_pose!r}) -- keep them in sync.")


DEFAULT = PlaceRewardConfig()


@dataclass(frozen=True)
class VisionRewardConfig:
    """Pure-vision per-hole success classifier (rewards/place/image_head.py's
    ImageSuccessPredictor) for place_large_cam -- evaluated ALONGSIDE (not
    fused with) PlaceRewardConfig's F/T-based StatefulGRU reward above, for
    comparing different information sources as a reward model.
    tests/1test_success_reward.py reads this automatically for
    --task place_large_cam (no --vision-run-dir flag needed; that flag
    overrides this when explicitly passed).

    ``run_dir`` is produced by image_head.py's `train-final` subcommand:
        python src/ptr/rewards/place/image_head.py train-final \\
            --clips "data/place_large_cam/episodes/*/raw/episode_*.npz" \\
            --encoder resnet18 --cameras rgb rgb_left_wrist rgb_right_wrist \\
            --roi rgb=448,520,1280,900 rgb_left_wrist=180,0,475,380 \\
                  rgb_right_wrist=0,0,640,512 \\
            --jitter-cameras rgb rgb_left_wrist --n-aug 6 --jitter-px 20 20 \\
            --output-dir data/place_large_cam/runs/<new_run_name>
    """
    run_dir: str | None = None   # set after image_head.py train-final
    device: str = "cpu"
    # Per-camera crop box (x0, y0, x1, y1) in SOURCE pixels, chosen by eye on
    # data/place_large_cam/episodes/2026-10-23 (2026-10-23). Pass them to image_head.py as --roi.
    # Boxes are NOT 5:4, so the resize to the model input stretches them; the head box touches
    # the right image edge and the left wrist box the top edge, where jitter is clipped (no pad).
    # Deployed models read their own copy from run_dir/config.json, so this dict is the reference.
    rois: dict[str, tuple[int, int, int, int]] = field(default_factory=lambda: {
        "rgb": (448, 520, 1280, 900),
        "rgb_left_wrist": (180, 0, 475, 380),   # 2026-10-24: new left wrist camera pose, box widened to 475
        "rgb_right_wrist": (0, 0, 640, 512),
    })
    # Chassis-fixed cameras to jitter-augment against mobile-base docking error
    # at training time (image_head.py's --jitter-cameras) -- NOT
    # rgb_right_wrist, which is ego-centric/self-correcting (see the crop-box
    # discussion). n_aug/jitter_px are an APPROXIMATE conversion of a ~1-2cm
    # translation / 5deg yaw docking-error estimate into source pixels, via the
    # pegboard's known hole pitch -- not derived from real camera intrinsics.
    jitter_cameras: tuple[str, ...] = ("rgb", "rgb_left_wrist")
    n_aug: int = 6
    jitter_px: tuple[int, int] = (20, 20)

    def __post_init__(self):
        missing = set(self.jitter_cameras) - set(self.rois)
        if missing:
            raise ValueError(
                f"jitter_cameras {sorted(missing)} not in rois {sorted(self.rois)}")


VISION_DEFAULT = VisionRewardConfig()


@dataclass(frozen=True)
class FusionRewardConfig:
    """The live pose + vision + F/T reward of PlaceLargeCamEnv (rewards/place/
    place_fusion_success_classifier.py): a vision_ft_gru.py ``train-final`` run with hole A/B outputs.
    ``run_dir=None`` falls back to PlaceRewardConfig's F/T-only StatefulGRU reward.

    Success and reward are different on purpose: the episode ends when min(A, B) >= success_prob_threshold
    for success_window steps (both holes in), while the reward is mean(A, B) every step ("dense_mean") or
    1.0 on the success step only ("sparse").
    """
    # PREVIOUS reward model. To revert: uncomment the next line, comment out the new ``run_dir`` below (policy_vision_run_dir is ignored for this kind of run).
    # Trained 2026-10-24 on data/place_large_cam/episodes/training2 (11 episodes, new left wrist camera,
    # left wrist box (180, 0, 475, 380)); its config.json carries the crop boxes and the encoder name.
    # run_dir: str | None = "data/place_large_cam/runs_training2/vision_ft_gru_w1_20261024_201413"
    #
    # NEW reward model (2026-11-10): frozen ResNet18 layer3 tokens + the frozen attention of the vision-only model + F/T, one model per hole, no relative pose
    # (rewards/place/vision_ft_attn_resnet.py). Hole A = left wrist (tight 120x120 box), hole B = head camera (box 1060, 657, 1260, 790); camera, box and weights come
    # from run_dir/config.json. Same fusion rule as before. Held-out evaluation episodes: hole A 98.2%, hole B 97.2%, whole task 98.5%; about 20 ms per step on 4 CPU threads.
    # CURRENT (2026-11-21, later): F/T-ONLY success classifier again, while the compliance gains and the speed are tested (Yan): the per-hole StatefulGRU trained on the all-conditions demos of BOTH objects pooled
    # (65 episodes, 76 clips; twist + wrench, no pose, no camera: rewards/place/ft_hole_gru.py, MODELS.md role F_ft_pooled_large_middle). tests/1test_success_reward.py --task place_large_cam reads this line.
    # Next: collect and label demos in the current setup, retrain the vision + F/T joint model, then swap to it. To switch, comment this line and uncomment one below (the --fusion-run-dir flag of
    # tests/1test_success_reward.py overrides it for one run without editing the config):
    # 2026-11-24: large_box2 = retrained with the bigger hole B head box (1020, 597, 1260, 790; input 224x272) on 34 old-jig + 11 new-jig + 2 demos of data/place_large_cam/episodes/2026-11-24 (HOLES["large_box2"] in
    # train_export_vision_ft_resnet.py). Use it only together with joint_warmstart joint_tcn_w5_20261124_box2 (POLICY_INPUT_JOINT below) and a NEW run folder: the state's camera features come from these crops.
    # PREVIOUS (to revert, together with joint_warmstart ...20261121_relabel): "data/vision_color_cue/deploy_resnet/large_newjig_relabel" (hole B box 1060, 657, 1260, 790).
    run_dir: str | None = "data/vision_color_cue/deploy_resnet/large_box2"
    # (the previous model's comment) 2026-11-21: vision + F/T joint (ResNet18), trained on 34 old-jig + 11 new-jig demos with Yan's re-labeled hole A/B labels (later hole A onset, earlier A offset, B kept to the end in 2 episodes); on the robot
    # run_dir: str | None = "data/vision_color_cue/deploy_resnet/large_newjig"   # the original labels, no re-labeling
    # run_dir: str | None = "data/vision_color_cue/deploy_resnet/large_newjig_trim5"   # same with the first and last 5 frames of each hole A success run set to false (trim3 = 3 frames)
    # run_dir: str | None = "data/pooled_large_middle_ft/runs/ft_hole/stateful_gru_wrench_enc_20261110_114104"   # F/T-only pooled over large + middle (F_ft_pooled_large_middle), the default until 2026-11-21
    # run_dir: str | None = "data/vision_color_cue/deploy_resnet/large"   # vision + F/T, attention trained jointly (G_vft_joint_resnet18; OLD-jig training: per-hole fine, but both holes inserted did not trip success on 2026-11-21)
    # run_dir: str | None = "data/place_large_cam/runs_ft_all_conditions/ft_hole/stateful_gru_wrench_enc_20261110_113540"   # F/T-only, large object only (F_ft_all_conditions)
    # The policy reads its vision input (PolicyInputConfig: 3 cameras x 512 ResNet18 global features, pretrained warm start) from the reward classifier. This legacy run keeps
    # supplying exactly those features, so the policy input does not change; the hole probabilities come from ``run_dir``. None = the new run's own attended vectors would be the
    # policy features (512-d: needs PolicyInputConfig n_cameras=2, camera_feat_dim=256, no vision_warmstart, and a fresh checkpoint / replay buffer).
    policy_vision_run_dir: str | None = "data/place_large_cam/runs_training2/vision_ft_gru_w1_20261024_201413"
    device: str = "cpu"                  # the robot runs jax-cpu; keep torch off the GPU
    num_threads: int | None = 4          # torch CPU threads for the ResNet18 encoder (~40 ms/step on 4 threads here)
    success_prob_threshold: float = 0.85  # the threshold the models were evaluated at
    success_window: int = 5              # consecutive steps (5 = 1 s @ 5 Hz). 10 (2 s) was tried on 2026-11-21 and returned to 5 the same day
    grace_period_seconds: float = 1.0    # output masked to 0 right after reset (see PlaceRewardConfig)
    reward_mode: str = "sparse"          # "dense_mean" | "sparse". 2026-11-21: sparse = 1.0 on the step success trips (min(A, B) >= threshold for success_window steps), else 0.0 (was dense_mean), as place_middle_cam
    # Visualization only (tests/1test_success_reward.py's force/torque bars), same as PlaceRewardConfig.
    force_max: float = 30.0
    torque_max: float = 6.0

    def __post_init__(self):
        if self.reward_mode not in ("dense_mean", "sparse"):
            raise ValueError(f"reward_mode must be dense_mean|sparse, got {self.reward_mode!r}")
        if self.success_window < 1:
            raise ValueError(f"success_window must be >= 1, got {self.success_window}")


FUSION_REWARD_DEFAULT = FusionRewardConfig()


@dataclass(frozen=True)
class PlaceResetConfig:
    """PlaceEnv._reset_robot(): reach a valid episode-start state -- gripper/
    object clear of contact, base+arm homed -- before each episode.
    """
    # -- Object-specific reset targets --------------------------------------
    # Named kFrame map annotations (mmt_zebase site's locations_map.json) the
    # ONE-TIME base positioning (PlaceEnv.reset_base_to_start()) drives to:
    # first the coarse reset_approach_base_frame, then reset_final_base_frame
    # repeated NUM_FINAL_APPROACH_ATTEMPTS times in a row for precision (see
    # that method's own docstring for the empirical rationale -- a single
    # attempt isn't accurate enough on real hardware).
    reset_approach_base_frame: str = "large_insertion_approach"
    reset_final_base_frame: str = "large_insertion_init"
    # kObject map annotation for the part held in the gripper for the whole
    # run (see mmt_online_rl_place_env.py's module docstring: engaged
    # manually once, before training starts).
    grasped_object_name: str = "large_metal_object"
    # Demonstration file (under task_assets_path/demonstrations_yan) for the
    # "demonstration" phase's arm_move_phases mechanism (mmt_zebase's
    # PtrTaskOnlineRl task).
    # 2026-10-23: recorded on tzkmc0003 at the current mobile-base position (its jig is the
    # tzkmc map's large_metal_object_jig, captured at the seated pose the same day), then its
    # place_target right arm-tip target was moved so the GRIPPER TIP sits exactly 15 cm above the
    # jig seat (x, y of the jig; z +0.15; orientation unchanged) -- the hover pose, see
    # backoff_distance/descent_distance below. Original recording: the same name without "_hover15".
    # 2026-11-21: re-recorded after the mobile base moved about 10 cm to the right (large_insertion_init/approach shifted); the right tip is already
    # about 14.5 cm above the seat (estimate), so no _hover15 edit. Lives in the 20261117_143116_yan_tzkmc0003 task folder (demonstrations_yan).
    # Earlier: "demonstration-right_arm-large_metal_object-20261023T171910_hover15.json".
    # 2026-11-21 (later, slightly changed grasping pose): recorded again with the mobile base calibrated (the only large demo kept in demonstrations_yan; the two earlier ones, ...110219 and ...130330, are in
    # demonstrations_yan_bak). Its right arm-tip target puts the gripper-tip hover 150.0 mm above the new seat (0.3 / 3.3 mm sideways, yaw within 0.2 deg, roll 2.4 deg off).
    demonstration_name: str = "demonstration-right_arm-large_metal_object-20261121T131835.json"
    # Named posture (mmt_zebase config/<robot>/common/postures.json) the reset's
    # "planned" phase returns the arms/lift to before the demonstration move.
    # place_large works with the RIGHT arm only: "ptr_top_down_right_only" has the
    # same lift/head/right-arm joints as "ptr_top_down" but parks the LEFT arm out of
    # the way instead of mirroring the right one.
    reset_posture_name: str = "ptr_top_down_cam_lar"   # TODO(tzkmc): posture is being recorded on the robot; keeps the left wrist camera fixed
    # Successful-insertion gripper-tip pose (x, y, z, roll, pitch, yaw; m/rad),
    # in the Δ-corrected DEMONSTRATED-CHASSIS frame -- normally captured via
    # tests/print_target_jig_pose.py while mobile_base_calibration_valid is
    # true (see that script's module docstring for why the Δ correction is
    # required, not a raw chassis_T_gripper_tip reading). This is the ground-
    # truth reference mmt_online_rl_place_env.py's assemble_state()/
    # _within_state_range()/the distance-shaped reward all measure against.
    #
    # NOT the same as demonstration_name's own place_target.arm_tip_targets --
    # that field is the pre-contact "ready to insert" pose the demonstration-
    # move reset drives to (mmt_zebase's own compliant/dithering insertion
    # controller does the final contact-making motion from there), not the
    # actual successful-insertion pose. This value instead comes from the
    # mmt_zebase map annotation large_metal_object_jig, which WAS captured
    # live while the gripper was truly at the successful-insertion
    # configuration (in map/global frame) -- re-expressed here in the
    # demonstrated-chassis frame via
    #   chassis_T_true_success = inverse(place_target.global_T_robot_target)
    #                            * global_T_large_metal_object_jig
    # (full SE(3) composition, both poses read at the same recording
    # session/base position, so this is equivalent to what a live
    # print_target_jig_pose.py run would report had it been run at that
    # exact successful-insertion moment instead of the demonstration's own
    # pre-contact place_target moment).
    # 2026-10-23, tzkmc0003: inverse(demo place_target.global_T_robot_target) * the tzkmc map's
    # large_metal_object_jig (checked against the live seated chassis_T_right_gripper_tip to ~4 mm).
    # NOTE: place_large_config.py (tzkm0004's values) is NOT updated; the cam env
    # (mmt_online_rl_place_large_cam_env.py) reads THIS file's value.
    # 2026-11-21 (new base position, new demonstration): the RAW gripper-tip pose read with tests/print_target_jig_pose.py --robot tzkmc0003
    # (mean of 5 snapshots) while the part was seated: x +0.516468 y -0.169553 z +0.922921 m, roll -177.7 pitch -4.4 yaw -92.0 deg. Used as-is with NO
    # Δ correction, because the demonstration was recorded in the same mobile-base configuration (same rule as place_middle_cam, 2026-11-18). After the
    # recalibration against this demonstration, Δ = (-0.026, 0.001, 0.016 m; yaw 0.8 deg), so the env's Δ-corrected pose at the seat reads about
    # (-7.6, -13.8, +3.6) mm off this target (mostly calibration error). The Δ-corrected alternative is (0.53066, -0.16272, 0.91927, -3.09559, -0.09410, -1.59465).
    # Earlier (old base position, 2026-10-23): (0.505532, -0.194820, 0.925756, -3.106150, -0.072600, -1.604504).
    # 2026-11-21 (later): slightly changed grasping pose -> the raw seated tip pose re-read the same way (mean of 10 snapshots, std 0): x +0.520444 y -0.170143 z +0.926110 m, roll -176.2 pitch -4.6 yaw -85.7 deg.
    # Change from the first-grasp value below: +4.0, -0.6, +3.2 mm in chassis x, y, z and +6.3 deg yaw. Base calibration was invalid at the time of reading (Δ = 0): the pose is raw, as before.
    # First-grasp value (2026-11-21): (0.516468, -0.169553, 0.922921, -3.101857, -0.077241, -1.605448).
    demonstrated_chassis_t_eef_target: tuple[float, float, float, float, float, float] = (
        0.520444, -0.170143, 0.926110, -3.075791, -0.080299, -1.495379)

    # "auto": run phase1_mode (below) to clear contact, then reset_base_arm()'s
    #   automated home motion, then reset_settle_seconds -- PlaceEnv's normal,
    #   semi-automated reset (see PlaceEnv._reset_robot()).
    # "manual": skip ALL of the above -- the operator repositions the arm/base/
    #   object by hand (teleop) between episodes and confirms once ready, via
    #   PlaceEnv._reset_manual(). Nothing here talks to mmt_zebase at all. Use
    #   before phase1's heuristic lift or reset_base_arm's automated homing are
    #   trusted on real hardware, or whenever full manual control is wanted.
    reset_mode: str = "auto"   # "auto" | "manual"
    # PlaceEnv._reset_phase1(): get the gripper/object CLEAR of contact BEFORE
    # reset_base_arm()'s automated home motion runs -- that motion is a fixed,
    # planner-driven trajectory that does NOT know to back off along the
    # insertion axis first, so running it directly against live contact risks a
    # large interaction force. Only consulted when reset_mode == "auto".
    #
    # "human": block on an operator confirmation each episode -- the expert
    #   teleops the arm clear of contact by hand, then confirms. Safe default;
    #   requires supervision every episode (no unattended training).
    # "heuristic": unattended -- lifts straight up (+Z, chassis frame) via
    #   MmtOnlineRlEnv.move_compliant_twist -- the SAME send_command/compliance
    #   path a policy action takes (yields instead of fighting resistance if
    #   contact isn't actually clear yet), unlike move_by_offset's
    #   motion-planner path (collision-aware but NOT compliant).
    phase1_mode: str = "human" # "human" | "heuristic"
    # "heuristic" only -- PLACEHOLDER values, not yet tuned on real hardware.
    phase1_lift_distance: float = 0.08     # stop once moved this far (m), chassis frame
    phase1_lift_speed: float = 0.0625      # constant commanded lift speed (m/s) -- matches
                                            # PlaceEnv's own MAX_SPEED (TELEOP_MAX_TRANSLATION_
                                            # VELOCITY * 0.5), same speed scale as a policy action
    phase1_max_duration: float = 10.0      # safety-cap duration (s) in case contact
                                            # resistance slows the actual displacement well
                                            # below commanded speed -- ALWAYS enforced, even
                                            # when the lift-distance stop is also set.

    # Per-episode arm-only reset (PlaceLargeCamEnv.RESET_ARM_MOVE_PHASES), four stages:
    #   1. back off +backoff_distance along chassis +Z (compliant),
    #   2. planned move to reset_posture_name (ptr_top_down_cam_lar),
    #   3. demonstration move (Δ-corrected demo target) = a HOVER pose: the demonstration file
    #      itself puts the gripper tip 15 cm above the jig seat (no bias),
    #   4. descend descent_distance along chassis -Z (compliant) to the episode start pose
    #      (2 cm above the seat by design, centered on the jig).
    # The mobile-base calibration must already be valid; the env never calibrates per episode.
    backoff_distance: float = 0.15    # m, stage 1
    # 2026-10-29: 0.13 (was 0.12). Logged episode starts (v1.1 run) were a median 35 mm above the seat
    # and the part first touched at a median 27 mm, so it had to descend ~9 mm before any contact.
    # 2026-11-21: 0.12 (was 0.13) for the new demonstration (...131835), whose hover is 150.0 mm above the new seat: the episode starts about 30 mm above the seat (20 .. 40 mm with the +-1 cm z draw).
    descent_distance: float = 0.12    # m, stage 4
    # Fixed wait after the reset_base_arm() call -- no live completion signal exists, so it must
    # cover all four stages. PLACEHOLDER (the old 3-stage reset used 9 s): time a full reset on
    # the robot and tune; too short races the settle/reward-baseline capture.
    # 2026-11-21: 10 s (was 12 s placeholder), Yan.
    episode_reset_wait_seconds: float = 10.0

    # Domain-randomize the per-episode "demonstration" phase's final target
    # (see envs/mmt_online_rl_env.py::ArmMovePhase.target_bias and
    # mmt_online_rl_place_env.py::_arm_move_phases_for_reset(), which draws
    # the actual bias each reset via self.np_random -- same reproducible-
    # under-a-seed convention as MmtEnvConfig.random_base_reset). No-op
    # unless random_target_bias_reset and at least one range component below
    # is nonzero. Only meaningful when reset_mode == "auto" (a "manual" reset
    # never builds a "demonstration" phase at all).
    random_target_bias_reset: bool = True    # gates only the random draw; the fixed center below always applies
    # meters, per-axis uniform in [-r, r] -- (x, y, z), independently settable
    # (e.g. (0.01, 0.01, 0.0) to randomize X/Y but leave Z untouched). This is
    # a CHASSIS-FRAME position offset (see ArmMovePhase.target_bias in
    # envs/mmt_online_rl_env.py for the authoritative frame detail) --
    # independent of random_target_bias_rpy_range below, i.e. randomizing yaw
    # does NOT perturb x/y/z (mmt_zebase composes them separately: xyz pre-
    # multiplied ahead of the target, rpy post-multiplied in the gripper
    # tip's own local frame). Z is left at 0 regardless -- 3D/4D's fixed/
    # learned Z is not what this initial-configuration randomization is
    # targeting, and _sample_target_bias() masks Z out for "3D" mode anyway
    # (see that method's docstring).
    # 2026-10-27 (4D): x 0 (off), y 1 cm, z 1 cm, CHASSIS frame. In the EEF-target frame (the state box
    # below) that is x_t +-1 cm, y_t 0 (target-x ~ -chassis-y, target-y ~ -chassis-x), and a start height
    # of 2..4 cm above the seat (3 cm +- 1 cm; z is only randomized because the action mode is 4D).
    # x: chassis +x (forward) only, uniform in [0, +1 cm] = center 0.005 +- range 0.005 (no backward x randomization); y, z: +-1 cm around 0.
    random_target_bias_xyz_range: tuple[float, float, float] = (0.005, 0.01, 0.01)
    # meters, (x, y, z), CHASSIS frame: the CENTER of the draw (see PlaceLargeCamEnv._sample_target_bias).
    # With the ranges all 0 this is a FIXED offset of the demonstration stage's end point (zero now: the
    # hover height lives in the demonstration file). Applied in every action mode (never masked).
    random_target_bias_xyz_center: tuple[float, float, float] = (0.005, 0.0, 0.0)
    # radians, per-axis uniform in [-r, r] -- (roll, pitch, yaw), independently
    # settable. Unlike random_target_bias_xyz_range above, this is a GRIPPER-
    # TIP-LOCAL orientation tilt, not a chassis-frame rotation -- it reorients
    # the target IN PLACE (about the tip's own axes) with no effect on its
    # position; see ArmMovePhase.target_bias's docstring for why that
    # distinction matters (a chassis-frame rotation would instead also move
    # the position, pivoting it about the chassis's own origin). Only yaw is
    # nonzero here -- roll/pitch are environment-owned (tilt hold) in "3D"/
    # "4D" mode and _sample_target_bias() masks them out regardless.
    # 2026-10-27: no orientation randomization (was yaw +-5 deg); the safety box's orientation limit,
    # PlaceStateRangeConfig below, is 0.15*pi = 27 deg (2026-11-17; was 15 deg).
    random_target_bias_rpy_range: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Seat calibration at the first reset of an actor process (real robot only; ON by default, after the F/T tare, teleop and gains confirmations; PTR_SEAT_CALIBRATION=0 skips it). On: the actor asks the operator to teleoperate the held object into the seat, reads the Δ-corrected
    # gripper-tip pose there, and from then on (this process only) (1) replaces the x, y, z of the EEF target (demonstrated_chassis_t_eef_target) by that seated position and (2) adds
    # the same offset, rotated into the chassis frame, to the center of the reset's target bias -- so the reset hovers above the physical seat and the pose features read zero at it,
    # whatever error the mobile-base pose estimation (Δ) or the grasp has this time. The environment variable PTR_SEAT_CALIBRATION overrides this flag without editing this file (robot PC): 1 = on, 0 = off.
    seat_calibration_prompt: bool = True

    def __post_init__(self):
        if self.reset_mode not in ("auto", "manual"):
            raise ValueError(
                f"reset_mode must be auto|manual, got {self.reset_mode!r}")
        if self.phase1_mode not in ("human", "heuristic"):
            raise ValueError(
                f"phase1_mode must be human|heuristic, got {self.phase1_mode!r}")
        if len(self.random_target_bias_xyz_range) != 3:
            raise ValueError(
                "random_target_bias_xyz_range must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_range!r}")
        if len(self.random_target_bias_xyz_center) != 3:
            raise ValueError(
                "random_target_bias_xyz_center must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_center!r}")
        if self.backoff_distance <= 0.0 or self.descent_distance <= 0.0:
            raise ValueError("backoff_distance and descent_distance must be > 0.")
        if len(self.random_target_bias_rpy_range) != 3:
            raise ValueError(
                "random_target_bias_rpy_range must have exactly 3 elements "
                f"(roll, pitch, yaw), got {self.random_target_bias_rpy_range!r}")
        if not self.reset_approach_base_frame:
            raise ValueError("reset_approach_base_frame must be a non-empty "
                             "named-frame map annotation id.")
        if not self.reset_final_base_frame:
            raise ValueError("reset_final_base_frame must be a non-empty "
                             "named-frame map annotation id.")
        if not self.grasped_object_name:
            raise ValueError("grasped_object_name must be a non-empty kObject "
                             "map annotation id.")
        if not self.demonstration_name:
            raise ValueError("demonstration_name must be a non-empty "
                             "demonstration filename.")
        if not self.reset_posture_name:
            raise ValueError("reset_posture_name must be a non-empty named "
                             "posture from postures.json.")
        if len(self.demonstrated_chassis_t_eef_target) != 6:
            raise ValueError(
                "demonstrated_chassis_t_eef_target must have exactly 6 "
                f"elements (x, y, z, roll, pitch, yaw), got "
                f"{self.demonstrated_chassis_t_eef_target!r}")


RESET_DEFAULT = PlaceResetConfig()


@dataclass(frozen=True)
class PlaceStateRangeConfig:
    """The per-step twist-safety box PlaceEnv._within_state_range() enforces, in the
    EEF-TARGET frame (lo <= predicted gripper-tip position <= hi, per axis; meters),
    plus the max orientation deviation. THE single definition: the env reads it, and so
    do the lightweight live viewers (tests/pose_action_viewer_while_learning.py) that
    must not import the env (jax/flax)."""
    position_lo: tuple[float, float, float] = (-0.05, -0.05, -0.05)
    position_hi: tuple[float, float, float] = (0.05, 0.05, 0.05)
    # Max rotation (rad, per axis of the relative rotation vector) from the eef-target
    # frame's own orientation. 0.15*pi (~27 deg) leaves a margin short of a half turn.
    orientation_range: float = 0.15 * math.pi
    # Reward of a step whose commanded twist would leave this box (the env then holds that step instead; same as place_middle_cam, 2026-11-18).
    # Not applied on the step that ends the episode with success, which keeps its success reward.
    out_of_range_reward: float = -0.1

    def __post_init__(self):
        if len(self.position_lo) != 3 or len(self.position_hi) != 3:
            raise ValueError("position_lo/position_hi must each have 3 elements (x, y, z).")
        if any(lo > hi for lo, hi in zip(self.position_lo, self.position_hi)):
            raise ValueError(f"position_lo {self.position_lo} must be <= position_hi "
                             f"{self.position_hi} on every axis.")
        if self.orientation_range <= 0.0:
            raise ValueError(f"orientation_range must be > 0, got {self.orientation_range}")


# place_large_cam: box in the EEF-target frame (rotated ~90 deg about z and flipped relative to the
# chassis: target-x ~ -chassis-y, target-y ~ -chassis-x, target-z ~ -chassis-z; z_t < 0 is ABOVE the
# seated pose). The new reset ends 3 cm above the seat, centered on the jig: expected start about
# (x_t, y_t, z_t) = (0, 0, -0.03) before Δ/controller error -- right on the edge of the tzkm0004 box
# (x_t >= 0), so this one is widened.
# PROVISIONAL: re-measure with tests/reset_robot.py --reset episode --iterations N, then tighten.
#   x_t -0.02 .. +0.05   y_t +-0.03   z_t +-0.05
# 2026-10-27: set to x_t +-3 cm, y_t +-3 cm, and 8 cm ABOVE .. 1 cm BELOW the seat, i.e. z_t -0.08 .. +0.01
# (z_t < 0 is above), so the randomized start height sits inside with margin (2..4 cm above the seat
# until 2026-10-29, 1..3 cm after descent_distance went from 0.12 to 0.13 m).
# The orientation limit is 0.15*pi = 27 deg (2026-11-17; was 15 deg) (per axis of the rotation from the target frame; it also bounds roll and
# pitch, which the tilt hold keeps near 0).
# 2026-11-21: x_t and y_t widened from +-3 cm to +-5 cm (the place_middle_cam box); z_t -0.08 .. +0.01, then the BELOW-the-seat limit widened from +0.01 to +0.05
# (z_t -0.08 .. +0.05: 8 cm above .. 5 cm below the seated pose) at Yan's request; then the ABOVE-the-seat limit tightened from -0.08 to -0.05 (z_t -0.05 .. +0.05, the same +-5 cm as x and y). The box is a hard
# limit in step(): a command that would leave it is replaced by a hold and the step gets the -0.1 out-of-range reward. Reset starts are about -25 .. -38 mm, inside.
STATE_RANGE_DEFAULT = PlaceStateRangeConfig(
    position_lo=(-0.05, -0.05, -0.05),
    position_hi=(0.05, 0.05, 0.05),
    orientation_range=0.15 * math.pi,
)


@dataclass(frozen=True)
class AlignmentBandConfig:
    """Small positive reward while the gripper tip stays ALIGNED with the jig target, i.e. within the pose-estimation error of the jig frame (2026-11-19, Yan):
    |x| and |y| <= ``position_xy`` and |yaw| <= ``yaw`` in the EEF-TARGET (jig) frame, evaluated on the pose AFTER the step. Only the sideways axes and yaw: z is the insertion direction (the
    episode starts about 2 cm above the target, so a z limit would flicker at the start) and roll/pitch stay with the outer PlaceStateRangeConfig box (the base calibration error is planar).

    Reward per step, in priority order: success step 1.0 (episode ends); a commanded move that would leave the PlaceStateRangeConfig box ``out_of_range_reward`` (-0.1, step held); pose in this band
    ``reward`` (+0.01); otherwise 0. A bonus that can be collected every step could teach the policy to hover instead of inserting: with discount gamma a stream of ``reward`` per step is worth
    reward / (1 - gamma), and a success only beats it while reward < 1 - gamma = 0.03 (gamma = 0.97, the --discount default), whatever step the success comes at. 0.01 keeps the whole hover stream
    at about a third of one success; the check below refuses anything at or above 0.03."""
    position_xy: float = 0.02             # m, per axis, jig-frame x and y
    yaw: float = math.radians(5.0)        # rad, jig-frame yaw
    reward: float = 0.01

    def __post_init__(self):
        if self.position_xy <= 0.0 or self.yaw <= 0.0:
            raise ValueError(f"position_xy and yaw must be > 0, got {self.position_xy}, {self.yaw}")
        if not 0.0 <= self.reward < 0.03:
            raise ValueError(f"alignment reward must be in [0, 0.03) (= 1 - gamma for gamma 0.97): at or above it, hovering in the band can be worth more than a success; got {self.reward}")


ALIGNMENT_BAND_DEFAULT = AlignmentBandConfig()   # +-2 cm sideways, +-5 deg yaw, +0.01 per step


@dataclass(frozen=True)
class FirstHoleRewardConfig:
    """One-time bonus for getting the FIRST hole in (same as place_middle_cam, 2026-11-19): the first step of an episode at which any single hole counts as inserted, the bonus ``reward`` (0.5) is
    paid once. A hole counts as inserted by the same rule as the success: its own classifier score >= ``threshold`` for ``window`` consecutive steps (the fusion reward's 0.85 and 5, a hold of 1 s at 5 Hz).
    Paid at most once per episode, so there is nothing to farm by pulling a peg out and putting it in again. The success (both holes in) still pays 1.0 and ends the episode, so a full insertion
    totals ``reward`` + 1.0 = 1.5. Added on top of the sparse success reward, the out-of-range penalty and the alignment band. Needs the per-hole scores of the fusion (vision + F/T) reward; ``reward`` 0 = off."""
    reward: float = 0.5
    threshold: float = 0.85
    window: int = 5

    def __post_init__(self):
        if self.reward < 0.0:
            raise ValueError(f"reward must be >= 0, got {self.reward}")
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")


FIRST_HOLE_REWARD_DEFAULT = FirstHoleRewardConfig()   # +0.5 once per episode when one hole holds >= 0.85 for 5 steps


@dataclass(frozen=True)
class ContactStateEncoderConfig:
    """PlaceStateEncoder's contact-state TCN (envs/mmt_online_rl_place_env.py):
    whether to warm-start from a pretrained rewards/place/contact_state_tcn.py
    checkpoint, and whether to freeze it during RL fine-tuning. Two
    independent knobs -- neither implies the other (e.g. a frozen
    from-scratch encoder is a valid, if unusual, ablation). Read directly by
    envs/mmt_online_rl_place_env.py::PlaceStateEncoder -- no CLI flags, same
    convention as PlaceRewardConfig/PlaceResetConfig above.
    """
    # Path to a contact_state_tcn.py train_final run dir (containing
    # model_final.pt) to warm-start from, or None for a fresh (from-scratch)
    # init. The configured directory must also carry the matching scaler.pkl;
    # input-scaler integration is tracked separately from weight warm-start.
    warmstart: str | None = None
    frozen: bool = False


ENCODER_DEFAULT = ContactStateEncoderConfig(
    # contact_state_tcn.py --train-final (window 5) on the staged 2026-10-07 + 2026-10-09
    # dataset (same clips as the reward model above). Unfrozen: finetuned by the critic loss at
    # PolicyInputConfig.encoder_lr_scale x the critic lr.
    warmstart="data/place_large/runs/contact_state_tcn_20261009_150701",
    frozen=False,
)


@dataclass(frozen=True)
class PolicyInputConfig:
    """Which input modalities the policy/critic see (envs/mmt_online_rl_place_large_cam_env.py:
    state_layout(), PlaceStateEncoder). The relative pose is always in. Edited here, not a CLI flag
    (same convention as ENCODER_DEFAULT). Changing a flag changes the state size, so it needs a
    fresh checkpoint dir and a fresh replay buffer.

      pose only:        use_ft=False, use_vision=False
      pose + F/T:       use_ft=True,  use_vision=False   (the earlier setup)
      pose + vision:    use_ft=False, use_vision=True
      all inputs:       use_ft=True,  use_vision=True

    The vision input is the reward model's own frozen ResNet18 feature (same crops, one forward
    pass shared with the reward -- PlaceFusionSuccessClassifier.encode_vision), stacked over
    ``vision_window`` ticks and read by a small trainable TCN head (VisionEncoder), built like the
    contact-state TCN. The ResNet itself is never trained.
    """
    use_ft: bool = True
    use_vision: bool = True
    vision_window: int = 5          # ticks (5 = 1 s at 5 Hz), like the contact window
    n_cameras: int = 3              # left wrist, head, right wrist (the reward run's cameras)
    camera_feat_dim: int = 512      # ResNet18 global-average-pooled feature
    camera_proj_dim: int = 64       # per-camera learned Dense before the TCN
    vision_embed_dim: int = 30      # vision latent, same size as CONTACT_EMBED_DIM
    # The contact and vision heads learn at this fraction of the critic's learning rate (they are
    # trained by the critic loss only -- the actor reads them through stop_gradient). Has no effect
    # on a frozen head.
    encoder_lr_scale: float = 0.1
    # Directory written by rewards/place/vision_encoder_pretrain.py (vision_encoder.msgpack): the
    # vision head starts from these weights instead of a random init. None = random init.
    vision_warmstart: str | None = None
    # Scale the relative-pose block inside the encoder (same as place_middle_cam, 2026-11-19): x, y, z become (value - box centre) / box half-width of STATE_RANGE_DEFAULT (the wall = +-1), yaw
    # sin / sin(orientation_range) and (cos - 1) / (1 - cos(orientation_range)) (the 27 deg wall = +-1 / -1). Raw, the box is only a few cm (+-0.05 m here) next to z-scored F/T features of size 1, so
    # the networks can hardly see where the wall is and keep pushing into it (middle's first run: over half of the policy's steps out of range). Same state layout and size; False = the old raw
    # pose (needed to evaluate checkpoints trained before this).
    pose_normalize: bool = True
    # How the camera features are made: "legacy" = the reward's policy_vision_run_dir model (3 cameras x 512, the old setup); "resnet_tcn" = the reward model's own two crops (hole A left wrist, hole B
    # head), ResNet18 layer4 global average per crop (2 x 512), computed in the same forward pass as the reward (FusionRewardConfig.policy_vision_run_dir is then NOT used).
    pool: str = "legacy"
    # JOINT F/T + vision encoder (same as place_middle_cam, 2026-11-18): ONE causal TCN over [F/T tick, camera features] per tick replaces BOTH the contact TCN and the vision head. Needs use_ft, use_vision,
    # pool="resnet_tcn" and vision_window == the 5-tick contact window. ``joint_warmstart`` = the folder written by exps/.../vision_color_cue/train_joint_tcn_large_newjig.py (joint_encoder.msgpack + the
    # F/T z-score scaler.pkl). joint_frozen=True: a fixed feature extractor (no gradient, weights never change).
    joint: bool = False
    joint_embed_dim: int = 60
    joint_channels: int = 64
    joint_warmstart: str | None = None
    joint_frozen: bool = True

    def __post_init__(self):
        if self.pool not in ("legacy", "resnet_tcn"):
            raise ValueError(f"pool must be legacy|resnet_tcn, got {self.pool!r}")
        if self.pool == "resnet_tcn" and (self.n_cameras, self.camera_feat_dim) != (2, 512):
            raise ValueError(f"pool=resnet_tcn needs n_cameras=2 and camera_feat_dim=512, got {self.n_cameras} x {self.camera_feat_dim}")
        if self.joint:
            if not (self.use_ft and self.use_vision and self.pool == "resnet_tcn"):
                raise ValueError("joint=True needs use_ft=True, use_vision=True and pool='resnet_tcn'")
            if self.vision_window != 5:
                raise ValueError(f"joint=True needs vision_window == the 5-tick contact window, got {self.vision_window}")
            if not self.joint_warmstart:
                raise ValueError("joint=True needs joint_warmstart (the trained joint encoder folder): the encoder is a pretrained feature extractor")
        if self.vision_window < 1:
            raise ValueError(f"vision_window must be >= 1, got {self.vision_window}")
        if not 0.0 < self.encoder_lr_scale <= 1.0:
            raise ValueError(f"encoder_lr_scale must be in (0, 1], got {self.encoder_lr_scale}")


# The old pose + F/T + vision input (3 cameras of the reward's ResNet18 features). Needs a reward whose classifier supplies those features (a fused vision + F/T model, not the F/T-only GRU) and a
# vision head warm start made on the OLD jig, so it is not the default now.
POLICY_INPUT_VISION = PolicyInputConfig(
    # vision_encoder_pretrain.py on data/place_large_cam/episodes/training2/raw (11 episodes), 1 epoch
    # (best leave-one-episode-out held-out loss; held-out AUC 0.998 for both holes).
    vision_warmstart="data/place_large_cam/rl_models/vision_encoder_w5_20261029_142728")
# 2026-11-21: first step on the new base position = pose + F/T only (no vision), to test the F/T-based success classifier and whether the compliance gains need tuning. State = contact window + pose.
POLICY_INPUT_FT_ONLY = dataclasses.replace(POLICY_INPUT_VISION, use_vision=False, vision_warmstart=None)
# 2026-11-21: the JOINT arm: F/T + the two ResNet18 camera features (hole A left wrist, hole B head) in ONE frozen 5-tick TCN -> 60-d embedding (+ the relative pose), replacing the contact TCN and the vision head.
# Trained by train_joint_tcn_large_newjig.py on the 34 old-jig training_all_conditions + 11 new-jig demos (the same data as the success classifier large_newjig). State = contact window + pose + vision window.
POLICY_INPUT_JOINT = PolicyInputConfig(
    use_ft=True, use_vision=True, pool="resnet_tcn", n_cameras=2, camera_feat_dim=512, vision_window=5,
    joint=True, joint_embed_dim=60, joint_channels=64, joint_frozen=True,
    joint_warmstart="data/place_large_cam/rl_models/joint_tcn_w5_20261124_box2")   # 2026-11-24: trained with the bigger hole B box (large_box2 classifier) + the 2026-11-24 demos. PREVIOUS: joint_tcn_w5_20261121_relabel, trained with the re-labeled labels, like the classifier (joint_tcn_w5_20261121 = the original labels; _trim5 / _trim3 = trimmed labels)
# First policy training on the new base position = the joint arm. The F/T-only setup is POLICY_INPUT_FT_ONLY (it needs its own checkpoint folder and replay buffer: the state size differs).
POLICY_INPUT_DEFAULT = POLICY_INPUT_JOINT


# Fraction of the raw teleop velocity ceiling (0.125 m/s, 0.2 rad/s per axis; robot_config.py) that
# is this task's maximal action speed: MAX_SPEED = 0.125 * 0.2 = 0.025 m/s and MAX_ANGULAR_SPEED =
# 0.2 * 0.2 = 0.04 rad/s. The shared robot_config.TELEOP_MAX_VELOCITY_FRACTION is 0.2 (the value the
# other tasks use). History: 0.1 from 2026-10-27, 0.2 on 2026-10-29, 0.1 again, 0.2 on 2026-10-31 for the
# compliant-gain robustness experiment (mmt_zebase tag ptr-place_large_cam-gains must hold the same value;
# check_zebase_gains compares both; z_bias_init below was last tuned for 0.1). The robot's teleop
# must use the same fraction (teleop_module's max_velocity_fraction, or the visualizer Teleop window's
# slider), or intervention actions are normalized by the wrong scale.
# 2026-11-21: 0.1 (half speed) from the compliance-gain stability test of the new base position; later the same day Yan moved it to 0.2 (the shared default, MAX_SPEED 0.025 m/s). check_zebase_gains requires
# teleop.json's max_velocity_fraction in mmt_zebase to equal this value. z_bias_init (-0.2027) is unchanged: at 0.2 it gives a -5 mm/s initial downward drift (-0.1003 would keep -2.5 mm/s).
TELEOP_VELOCITY_FRACTION = 0.2   # z, yaw / wx (and the shared 0.2 default); x and y use TELEOP_VELOCITY_FRACTION_XY below

# 2026-11-21 (Yan): x and y run at half that speed. Measured step period 0.229 s: at 0.2 one full xy action moved the tip 5.7 mm per step, as big as the alignment tolerance of the small hole B; at 0.1 it is
# 2.9 mm (MAX_SPEED_XY = 0.0125 m/s). z and yaw keep 0.2. The policy's xy action scale follows this value. teleop.json is unchanged (max_translation_velocity 0.125 on every axis, max_velocity_fraction 0.2): the teleoperator
# sets the per-axis fractions in the visualizer's Teleop window (translation x 0.1, y 0.1, z 0.2; rotations 0.2), and PlaceLargeCamEnv prints them at the actor's start (teleop_velocity_fraction_notice) before the
# operator confirms. A human xy push faster than 0.0125 m/s is clipped to +-1 in the stored action.
TELEOP_VELOCITY_FRACTION_XY = 0.1

# Episode truncation horizon in policy steps (5 Hz): 250 steps = 50 s. It was 150 (30 s) until 2026-11-21, when Yan raised it so the policy has time to search and correct before the episode is cut.
MAX_TRAJ_LENGTH = 250


# mmt_zebase git tag holding the controller gains place_large_cam is run with. Moving the tag is how
# you deliberately accept new gains. Two tags exist:
#   ptr-place_large_cam-gains       the current place_large_cam setup on the new base position (the default). Since 2026-11-23, in
#                                   zzk_api_server.json (policy) and teleop.json (both arms): wrench 0.05x3/2,2,2, pose 16 on every axis,
#                                   velocity 16x3/32,32,16, pose_deviation_limit 0.01 m / 0.1 rad (halved: the deviation limit caps the push
#                                   into contact, about pose gain x limit; z pose gain 16 restores the downward push for insertion), teleop
#                                   max_velocity_fraction 0.2. Earlier the same week: wrench rx 1.0, pose z 4, limits 0.02 / 0.2. The check compares
#                                   the WHOLE hybrid_cartesian_controller_parameters block (all gains and both deviation limits). Reset phases
#                                   use their own block at the robot default gains (wrench 0.05/2.0, pose 16, velocity 16), not these files.
#   ptr-place_large_cam-demo-gains  demo-collection (training2) gains, teleop max_velocity_fraction 0.2
#                                   (color-marker experiment, 2026-11-02)
# Select the other tag with PTR_ZEBASE_GAINS_TAG=ptr-place_large_cam-demo-gains.
ZEBASE_GAINS_TAG = os.environ.get("PTR_ZEBASE_GAINS_TAG", "ptr-place_large_cam-gains")
_ZEBASE_GAIN_FILES = ("mmt/zebase/config/common/zzk_api_server.json",
                      "mmt/zebase/config/tzkmc/common/teleop.json")


def _find_zebase_root() -> Path | None:
    candidates = [os.environ.get("ZEBASE_ROOT"), "~/dev/mmt/mmt_zebase",
                  "~/Documents/mmt_zebase", "~/mmt_zebase"]
    for candidate in candidates:
        if candidate and (Path(candidate).expanduser() / ".git").exists():
            return Path(candidate).expanduser()
    return None


def _hybrid_params(teleop_or_server: dict, arm: str | None) -> dict:
    if arm is None:
        return teleop_or_server["hybrid_cartesian_controller_parameters"]
    return next(m for m in teleop_or_server["part_spacemouse_command_maps"]
                if m["part_name"] == f"{arm}_arm")["hybrid_cartesian_controller_parameters"]


def check_zebase_gains(arm: str, tag: str = ZEBASE_GAINS_TAG) -> str:
    """Raise if the mmt_zebase checkout's controller gains differ from those at git `tag`;
    return a printable summary of the values in use (full diagonals) for the operator.

    Compares the working-tree hybrid_cartesian_controller_parameters of zzk_api_server.json
    (policy commands) and tzkmc/common/teleop.json's left_arm and right_arm entries (operator
    interventions) with the same files at `tag`, plus teleop's max_velocity_fraction ==
    TELEOP_VELOCITY_FRACTION. Reads the checkout, not the running robot (the gains aren't
    in the ZZK status), so it only proves the robot's config if it was deployed from that
    checkout. No checkout -> returns a "NOT verified" summary. A missing tag raises (git
    fetch --tags). PTR_SKIP_ZEBASE_GAINS_CHECK=1 skips the comparison (debugging only)."""
    root = _find_zebase_root()
    if root is None:
        return (f"  mmt_zebase gains NOT verified: no checkout found (set ZEBASE_ROOT), "
                f"tag {tag} not compared.")

    def at_tag(path: str) -> dict:
        shown = subprocess.run(["git", "-C", str(root), "show", f"{tag}:{path}"],
                               capture_output=True, text=True)
        if shown.returncode != 0:
            raise RuntimeError(f"cannot read {path} at git tag {tag} in {root} "
                               f"(git fetch --tags?): {shown.stderr.strip()}")
        return json.loads(shown.stdout)

    now = [json.loads((root / f).read_text()) for f in _ZEBASE_GAIN_FILES]
    ref = [at_tag(f) for f in _ZEBASE_GAIN_FILES]
    sections = (("zzk_api_server.json (policy)", None, 0),
                ("teleop.json left_arm (intervention)", "left", 1),
                ("teleop.json right_arm (intervention)", "right", 1))
    wrong, lines = [], []
    for name, part, index in sections:
        n, r = now[index], ref[index]
        got, want = _hybrid_params(n, part), _hybrid_params(r, part)
        if got != want:
            wrong += [f"{name}: {k} = {got.get(k)} (tag: {want.get(k)})"
                      for k in want if got.get(k) != want[k]]
        lines.append(f"  {name}:"
                     f"\n    pose_deviation_limit trans/rot = {got['pose_deviation_limit_translation']}"
                     f" / {got['pose_deviation_limit_rotation']},"
                     f" angular_deceleration = {got['angular_deceleration_to_deviation_limit']}")
        for key in ("wrench_gain_matrix", "pose_gain_matrix", "velocity_gain_matrix"):
            diagonal = [got[key]["data"][i][i] for i in range(6)]
            lines.append(f"    {key[:-12]:<8} diag (x y z roll pitch yaw) = {diagonal}")
    fraction = now[1]["max_velocity_fraction"]
    if not math.isclose(fraction, TELEOP_VELOCITY_FRACTION):
        wrong.append(f"teleop.json: max_velocity_fraction={fraction} "
                     f"(TELEOP_VELOCITY_FRACTION={TELEOP_VELOCITY_FRACTION})")
    if fraction != ref[1].get("max_velocity_fraction"):
        wrong.append(f"teleop.json: max_velocity_fraction={fraction} "
                     f"(tag: {ref[1].get('max_velocity_fraction')})")
    lines.append(f"  teleop max_velocity_fraction = {fraction}")
    if wrong and os.environ.get("PTR_SKIP_ZEBASE_GAINS_CHECK") != "1":
        raise ValueError(
            f"mmt_zebase gains in {root} differ from git tag {tag} (the ones place_large_cam "
            "was tuned with):\n  " + "\n  ".join(wrong) +
            "\nRestore them, or move the tag on purpose.")
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", f"{tag}^{{commit}}"],
                          capture_output=True, text=True).stdout.strip()
    status = "DIFFERS (check skipped)" if wrong else "matches"
    return f"  mmt_zebase gains {status} tag {tag} ({head}):\n" + "\n".join(lines)


@dataclass(frozen=True)
class PlaceActionConfig:
    """Place policy action contract and environment-owned motion.

    ``3D``: policy ``[vx, vy, yaw_rate]``; fixed downward chassis-Z velocity;
      geometric two-DoF tilt hold.
    ``4D``: policy ``[vx, vy, vz, yaw_rate]``; learned chassis-Z velocity;
      geometric two-DoF tilt hold.
    ``5D``: policy ``[vx, vy, vz, wx, wz]`` (2026-11-21): the 4D action plus a learned
      rotation rate about CHASSIS +X (the same axis as the teleop frame's x); the
      geometric tilt hold stays on the remaining tilt axis only (its chassis-x part
      is removed), and ``tilt_x_limit`` bounds the learned tilt. Not the default.
    ``6D``: policy ``[vx, vy, vz, wx, wy, wz]``; original unrestricted full
      twist, with no environment-owned orientation correction.
    """
    mode: str = "3D"
    fixed_downward_speed: float = -0.01  # m/s in chassis Z; used only in 3D
    orientation_hold_gain: float = 2.0   # 1/s; used only in 3D/4D
    max_orientation_hold_rate: float = 0.02  # rad/s; used only in 3D/4D (<= MAX_ANGULAR_SPEED = 0.02)
    # "4D"/"6D" only (learned Z -- "3D" has no such action dim, see
    # fixed_downward_speed above instead): the FRESH, untrained SAC actor's
    # mean output for the Z action dim is forced to exactly this constant
    # (pre-tanh), for EVERY state (see training/mmt_online_rl.py::
    # make_sac_state_agent's policy_output_bias_init -- zeros that Dense
    # layer's Z-column kernel too, not just its bias, since Xavier-uniform
    # init is NOT small-scale and would otherwise dominate/flip the sign of
    # a bias-only patch) -- a SOFT exploration prior encouraging descent, not
    # a constraint: ordinary gradients touch both zeroed params like any
    # other from the first training step onward, free to move away from this
    # (e.g. to retract when stuck). 0.0 = no bias, plain zero-init.
    #
    # The untrained policy's INITIAL mean Z-velocity is -2.5 mm/s, i.e. solve
    # tanh(z_bias_init) * MAX_SPEED = -0.0025 for MAX_SPEED = 0.0125 m/s (TELEOP_VELOCITY_FRACTION = 0.1):
    #   z_bias_init = arctanh(-0.0025 / 0.0125) = arctanh(-0.2) ~= -0.2027
    # (history: -0.1003 gave the same -2.5 mm/s at MAX_SPEED 0.025 (fraction 0.2, 2026-10-29);
    # -0.4236 gave -10 mm/s at MAX_SPEED 0.025, the old "3D" fixed_downward_speed, and
    # -5 mm/s at MAX_SPEED 0.0125).
    z_bias_init: float = -0.2027
    # "5D" only: the largest tilt (rad) of the tool axis about chassis +X, measured from the reset orientation, that the learned wx may build up (8 deg). A wx that
    # would tilt further out is zeroed, and past the limit the environment returns the tilt at ``orientation_hold_gain`` (capped by ``max_orientation_hold_rate``).
    tilt_x_limit: float = math.radians(8.0)

    def __post_init__(self):
        if self.mode not in ("3D", "4D", "5D", "6D"):
            raise ValueError(
                f"Place action mode must be 3D|4D|5D|6D, got {self.mode!r}")
        if self.tilt_x_limit <= 0.0:
            raise ValueError(f"tilt_x_limit must be > 0, got {self.tilt_x_limit}")
        if self.fixed_downward_speed > 0.0:
            raise ValueError(
                "fixed_downward_speed must be <= 0 in chassis Z "
                f"(negative is downward), got {self.fixed_downward_speed}")
        if self.orientation_hold_gain < 0.0:
            raise ValueError(
                f"orientation_hold_gain must be >= 0, got {self.orientation_hold_gain}")
        if self.max_orientation_hold_rate < 0.0:
            raise ValueError(
                "max_orientation_hold_rate must be >= 0, got "
                f"{self.max_orientation_hold_rate}")


ACTION_DEFAULT = PlaceActionConfig(mode="4D")


@dataclass(frozen=True)
class PlaceResidualConfig:
    """Bang-bang (constant-speed, NOT proportional) base/"attractor" policy
    for residual RL -- see training/mmt_online_rl_residual.py and
    envs/mmt_online_rl_place_env.py::bang_bang_attractor_action, which reads
    this. "4D" mode only ([vx,vy,vz,yaw_rate] -- see PlaceActionConfig.mode).

    Direction: toward the jig/EEF-target frame's origin on EACH of x, y, z,
    and yaw, independently -- i.e. ``-sign(component)`` -- at a FIXED speed
    regardless of distance (no proportional term, no deadband). The residual
    SAC policy is expected to smooth over this base policy's rough edges
    (e.g. sign-chatter right at the origin) and correct its known
    miscalibration: the true successful-insertion region is offset ~2cm in
    x/y from the assumed origin, due to camera pose-estimation error -- the
    base policy alone will just oscillate around the WRONG center; closing
    that gap (and handling contact) is the residual's whole job.
    """
    xy_speed: float = 0.005   # m/s, jig-frame x AND y (same magnitude both axes)
    z_speed: float = 0.01     # m/s, jig-frame z
    yaw_speed: float = 0.016  # rad/s, jig-frame yaw -- 40% of MAX_ANGULAR_SPEED,
                              # matching z_speed's 40% of MAX_SPEED (units differ,
                              # so matched by FRACTION of each axis's own max, not
                              # by raw number)

    def __post_init__(self):
        for name in ("xy_speed", "z_speed", "yaw_speed"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"PlaceResidualConfig.{name} must be >= 0, "
                                 f"got {getattr(self, name)} (direction is handled "
                                 f"separately via -sign(component), not by this sign).")


RESIDUAL_DEFAULT = PlaceResidualConfig()
