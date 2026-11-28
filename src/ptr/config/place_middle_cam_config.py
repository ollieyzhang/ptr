#!/usr/bin/env python3
"""Tunable PlaceSuccessClassifier + PlaceEnv reset parameters -- single source
of truth.

Scope: PLACE-ONLY tuning, edited directly here rather than exposed as CLI
flags or env/task constructor kwargs -- same convention as pick_config.py
(see that file's module docstring) and 1test_success_reward.py's own doc
("edit those files to change behavior"). Five dataclasses:
  * PlaceRewardConfig -- PlaceSuccessClassifier (F/T-based StatefulGRU) reward tuning.
  * VisionRewardConfig -- the pure-vision per-hole classifier (image_head.py's
    ImageSuccessPredictor), evaluated alongside PlaceRewardConfig for comparing
    reward-model information sources -- see tests/1test_success_reward.py.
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

import json
import math
import os
import subprocess
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PlaceRewardConfig:
    # 2026-10-16: place_middle reward GRU with use_pose=True -- twist (pose_diff) +
    # wrench + the gripper-tip pose in the EEF-TARGET (jig) frame. Trained on the 11
    # clips (3 recordings) of data/place_middle/episodes/2026-10-16/dataset/, each
    # converted with its OWN mobile-base calibration (chassis_T_demonstrated_chassis,
    # saved by the ripper; classifier_common.py::pose_in_eef_target_frame -- the same
    # formula as the env's _eef_target_T_chassis), via
    # `insertion_gru.py --train-final --use-pose --task place_middle`. In-sample offline
    # check at threshold 0.85 x 5 steps: 197 of 329 success steps fired, 2 false fires
    # on 1,894 other steps. NOT YET VALIDATED LIVE on the real robot (next step:
    # tests/1test_success_reward.py --task place_middle --mode log).
    checkpoint_path: str | None = "data/place_middle/runs/stateful_gru_wrench_enc_20261016_193013/model_final.pt"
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
    use_pose: bool = True
    # "sparse": reward is 1.0 on the same sustained-success step that ends the
    #   episode (see PlaceSuccessClassifier.is_success()), 0.0 every other step.
    # "dense": reward is the raw per-step P(success) from the StatefulGRU (the
    #   original behavior, kept for comparison/ablation).
    reward_mode: str = "sparse"         # "sparse" | "dense". 2026-11-18: sparse (was dense): a dense P(success) reward is wrong when the reward model is noisy
    success_prob_threshold: float = 0.85 # sustained-success P(success) cutoff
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
    torque_max: float = 15.0             # |T| (N*m) that fills the torque bar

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
    ImageSuccessPredictor) for place_middle_cam -- evaluated ALONGSIDE (not
    fused with) PlaceRewardConfig's F/T-based StatefulGRU reward above, for
    comparing different information sources as a reward model.
    tests/1test_success_reward.py reads this automatically for
    --task place_middle_cam (no --vision-run-dir flag needed; that flag
    overrides this when explicitly passed).

    ``run_dir`` is produced by image_head.py's `train-final` subcommand:
        python src/ptr/rewards/place/image_head.py train-final \\
            --clips "data/place_middle_cam/episodes/*/raw/episode_*.npz" \\
            --encoder resnet18 --cameras rgb rgb_left_wrist rgb_right_wrist \\
            --roi rgb=512,320,1280,1024 rgb_left_wrist=272,134,464,326 \\
                  rgb_right_wrist=420,220,640,512 \\
            --jitter-cameras rgb rgb_left_wrist --n-aug 6 --jitter-px 20 20 \\
            --output-dir data/place_middle_cam/runs/<new_run_name>
    """
    run_dir: str | None = (
        "data/place_middle_cam/runs/"
        "final_resnet18_224x280_rgb+rgb_left_wrist+rgb_right_wrist_20261021_144354")
    device: str = "cpu"
    # Per-camera crop box (x0, y0, x1, y1) in SOURCE pixels -- chosen by hand
    # against episode_001 of data/place_middle_cam/episodes/2026-10-21/.
    # Head/left-wrist are chassis-fixed, cropped to the table/fixture area with
    # margin for mobile-base docking error; right-wrist is cropped TIGHT to
    # ONLY the red (hole-B) marker by design -- its apparent confidence on
    # hole A comes from a learned A/B correlation, not direct sight (see
    # ImageSuccessPredictor's single-camera ablation view in
    # tests/1test_success_reward.py's vision windows).
    #
    # This is the canonical reference for re-running image_head.py's
    # `extract`/`cv`/`train-final` on this task (pass it as `--roi`) -- it is
    # NOT read at live-inference time: a deployed ImageSuccessPredictor always
    # loads its OWN authoritative copy from run_dir/config.json, so editing
    # this dict alone does not change what a given run_dir does; retrain to
    # pick up a new box.
    rois: dict[str, tuple[int, int, int, int]] = field(default_factory=lambda: {
        "rgb": (512, 320, 1280, 1024),
        "rgb_left_wrist": (272, 134, 464, 326),
        "rgb_right_wrist": (420, 220, 640, 512),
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
    """The live hole A / hole B reward of place_middle_cam (rewards/place/place_fusion_success_classifier.py), the same fusion style as place_large_cam: success = min(A, B) >=
    success_prob_threshold for success_window steps (both holes in), reward = mean(A, B) every step ("dense_mean") or 1.0 on the success step only ("sparse").

    ``run_dir``: frozen ResNet18 layer3 tokens + the frozen attention of the vision-only model + F/T, one model per hole, no relative pose
    (rewards/place/vision_ft_attn_resnet.py). Hole A = left wrist (box 272, 134, 464, 326), hole B = right wrist (box 420, 220, 640, 512); camera, box and weights come from
    run_dir/config.json. The 2026-11-10 model (old jig; held-out hole A 98.0%, hole B 98.4%, whole task 99.0%) was replaced on 2026-11-18 by the new-jig retrained one, see ``run_dir`` below;
    about 20 ms per step on 4 CPU threads.
    tests/1test_success_reward.py --task place_middle_cam builds this reward automatically. ``run_dir=None`` = no fusion reward (PlaceRewardConfig's F/T-only reward).
    """
    # Vision + F/T reward RETRAINED for the new jig table (2026-11-18): frozen ResNet18 layer3 tokens + the frozen attention of the NEW vision-only model + F/T, one model per hole, no pose. Trained on CPU
    # (exps/.../vision_color_cue/train_newjig_cpu.py) on the previous 31 augmented all-conditions demos + 14 new-jig demos (data/place_middle_cam/episodes/2026-11-18). Held-out new-jig episodes (evaluation_newjig
    # 004, 006, 013): hole A 99.0%, hole B 90.1%, live rule (min >= 0.85 for 5 steps) trips 3-4 frames after the label, no false trips; old jig unchanged (99.5% / 98.7%). Checked live on the robot with
    # tests/1test_success_reward.py. The sparse reward needs only this success detector. To go back, swap the ``run_dir`` lines (the F/T-only and the old-jig vision + F/T models stay below).
    # 2026-11-27: fp8 = the same recipe retrained with 10 more demos that contain many false predictions (53 episodes; train_middle_extra_cpu.py). Hole A false positives are much lower live (tested on the robot); hole B
    # false positives on unseen poses are about the same as before (F/T + vision look alike at the false poses), so a human intervenes when the success prediction is wrong. Previous model: runs/fused_frozen_attn (the line below).
    run_dir: str | None = "data/new_jig_table/place_middle_cam/runs/fused_frozen_attn_20261127_fp8"
    # run_dir: str | None = "data/new_jig_table/place_middle_cam/runs/fused_frozen_attn"   # the 2026-11-18 new-jig model (before the 2026-11-27 false-positive demos)
    # run_dir: str | None = "data/pooled_large_middle_ft/runs/ft_hole/stateful_gru_wrench_enc_20261110_114104"   # F/T-only (no camera), the 2026-11-18 stand-in
    # run_dir: str | None = "data/vision_color_cue/fused_frozen_attn/resnet18/middle"                          # vision + F/T of the OLD jig (fails on the new jig)
    policy_vision_run_dir: str | None = None   # no policy reads vision features from this reward yet
    policy_pool: str = "jax"                   # the policy's attended vectors come from the JAX copy of the frozen attention (jax_attention_pool.py); "torch" = the reward's own pool (identical to ~1e-6)
    device: str = "cpu"                  # the robot runs jax-cpu; keep torch off the GPU
    num_threads: int | None = 4          # torch CPU threads for the ResNet18 encoder
    success_prob_threshold: float = 0.85  # the threshold the models were evaluated at
    success_window: int = 5              # consecutive steps (5 = 1 s @ 5 Hz)
    grace_period_seconds: float = 1.0    # output masked to 0 right after reset
    reward_mode: str = "sparse"          # "dense_mean" | "sparse". 2026-11-18: sparse = 1.0 on the step success trips (min(A, B) >= threshold for success_window steps), else 0.0 (was dense_mean)
    # Visualization only (tests/1test_success_reward.py's force/torque bars).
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
    reset_approach_base_frame: str = "middle_insertion_approach"
    reset_final_base_frame: str = "middle_insertion_init"
    # kObject map annotation for the part held in the gripper for the whole
    # run (see mmt_online_rl_place_env.py's module docstring: engaged
    # manually once, before training starts).
    grasped_object_name: str = "middle_metal_object"
    # Demonstration file (under task_assets_path/demonstrations_yan) for the
    # "demonstration" phase's arm_move_phases mechanism (mmt_zebase's
    # PtrTaskOnlineRl task).
    demonstration_name: str = "demonstration-right_arm-middle_metal_object-20261118T174505.json"   # 2026-11-18 re-recorded after the jig table moved (was ...20261021T090847.json)
    # Named posture (mmt_zebase config/<robot>/common/postures.json) the ONE-TIME base positioning
    # (reset_base_to_start()) moves the arms/lift to. The per-episode reset has no planned move any more
    # (2026-11-18), so it only matters there. 2026-11-18: "ptr_top_down_cam_mid" (was
    # "ptr_top_down_right_only", which parks the left arm out of the way).
    reset_posture_name: str = "ptr_top_down_cam_mid"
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
    # mmt_zebase map annotation middle_metal_object_jig, which WAS captured
    # live while the gripper was truly at the successful-insertion
    # configuration (in map/global frame) -- re-expressed here in the
    # demonstrated-chassis frame via
    #   chassis_T_true_success = inverse(place_target.global_T_robot_target)
    #                            * global_T_middle_metal_object_jig
    # (full SE(3) composition, both poses read at the same recording
    # session/base position, so this is equivalent to what a live
    # print_target_jig_pose.py run would report had it been run at that
    # exact successful-insertion moment instead of the demonstration's own
    # pre-contact place_target moment).
    # 2026-11-18 (jig table moved): the RAW gripper-tip pose read with tests/print_target_jig_pose.py --robot tzkmc0003
    # while the gripper held the part in the correct insertion configuration (x +0.6463 y -0.3446 z +0.9854 m, roll -178.1
    # pitch -0.4 yaw -95.9 deg, chassis_T_right_gripper_tip). It is used as-is, with NO Δ correction, because the new
    # demonstration (demonstration-right_arm-middle_metal_object-20261118T174505) was recorded in the same mobile-base
    # configuration, so its demonstrated chassis frame is this session's chassis frame (Yan, 2026-11-18). The new
    # demonstration's right tip target (x 0.640 y -0.344 m) agrees with this x, y within 1 cm. Needs the base calibration
    # to be redone against the new demonstration (Δ is still the old demonstration's), see tests/print_target_jig_pose.py.
    # Earlier values: (0.6466, -0.2619, 0.9738, -3.12065, 0.0, -1.65632) = the Δ-corrected pose in the OLD demonstration's
    # frame; (0.559305, -0.275109, 1.004599, -3.101315, -0.012309, -1.630130) = from the old map, about 10 cm off in x.
    demonstrated_chassis_t_eef_target: tuple[float, float, float, float, float, float] = (
        0.6463, -0.3446, 0.9854, -3.10843, -0.00698, -1.67377)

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

    # Fixed wait after the per-episode reset_base_arm() call in
    # PlaceEnv._reset_robot() -- an override of cfg.online_rl_reset_wait_seconds
    # (25s), which stays sized for the much heavier ONE-TIME full base+arm
    # reset_base_to_start(). RESET_ARM_MOVE_PHASES is arm-only with no base
    # motion, so it finishes faster -- empirically timed in loopback. No live
    # completion signal exists to poll instead (see reset_base_arm()'s
    # docstring) -- re-tune this if you see races (settling/reward-baseline
    # capture starting before the robot's actually done). Also read by offline
    # tools (e.g. generate_reward_replay_video.py) that simulate the training
    # loop's episode/reset segmentation over a continuous demo recording --
    # kept here (not a local constant in mmt_online_rl_place_env.py) so both
    # stay in sync automatically.
    # PLACEHOLDERS (2026-11-16), copied from place_large_cam_config.py so the env copy imports; NOT measured for the middle object on tzkmc0003.
    backoff_distance: float = 0.08    # m, stage 1 of the arm reset (2026-11-18: was 0.15 with the large-object four-stage reset)
    descent_distance: float = 0.13    # m, UNUSED since 2026-11-18 (the middle reset has no descent stage); kept so old code still reads it
    episode_reset_wait_seconds: float = 6.0   # 2026-11-18: 6 s (was 9 s); fixed wait, no completion signal -- raise it if the next episode starts before the arm stops
    # Fixed wait for a reset whose "demonstration" phase also requests mobile-
    # base calibration (see mmt_online_rl_place_env.py::_arm_move_phases_for_reset())
    # -- calibration adds a head sweep, a wait for a valid localization
    # estimate, looking at the fixture, settling, and a pose-estimation
    # request/response round trip BEFORE the demonstration move itself even
    # starts (see ptr_task_online_rl.cc's kDemonstrationMove/
    # perform_mobile_base_calibration handling), none of which
    # episode_reset_wait_seconds above was timed to include. PLACEHOLDER: not
    # yet empirically tuned on real hardware/loopback -- if
    # _confirm_mobile_base_calibration() raises "did not advance" on a
    # calibrating reset that mmt_zebase's own terminal shows as having
    # actually succeeded (just slowly), this is too short; re-tune it, not
    # the non-calibrating field above.
    episode_reset_wait_seconds_with_calibration: float = 30.0

    # Whether the per-episode "demonstration" phase's mobile-base calibration
    # (see envs/mmt_online_rl_env.py::ArmMovePhase.perform_mobile_base_calibration)
    # runs every episode, or only once per base placement -- reused via
    # mmt_zebase's process-wide cache (and PlaceEnv._base_calibration_pending
    # on this side) for every later episode. Only meaningful when
    # reset_mode == "auto". The mobile base is fixed for the whole online-RL
    # run (see reset_base_to_start()), so a single calibration right after
    # the base is positioned is normally enough; True costs the camera-sweep
    # time (a few seconds) on EVERY episode -- only set it if the base or jig
    # can actually move mid-run and recalibration is genuinely needed.
    calibrate_every_episode: bool = False

    # Domain-randomize the per-episode "demonstration" phase's final target
    # (see envs/mmt_online_rl_env.py::ArmMovePhase.target_bias and
    # mmt_online_rl_place_env.py::_arm_move_phases_for_reset(), which draws
    # the actual bias each reset via self.np_random -- same reproducible-
    # under-a-seed convention as MmtEnvConfig.random_base_reset). No-op
    # unless random_target_bias_reset and at least one range component below
    # is nonzero. Only meaningful when reset_mode == "auto" (a "manual" reset
    # never builds a "demonstration" phase at all).
    random_target_bias_reset: bool = True
    # meters, per-axis uniform in [-r, r] -- (x, y, z), independently settable
    # (e.g. (0.01, 0.01, 0.0) to randomize X/Y but leave Z untouched). This is
    # a CHASSIS-FRAME position offset (see ArmMovePhase.target_bias in
    # envs/mmt_online_rl_env.py for the authoritative frame detail) --
    # independent of random_target_bias_rpy_range below, i.e. randomizing yaw
    # does NOT perturb x/y/z (mmt_zebase composes them separately: xyz pre-
    # multiplied ahead of the target, rpy post-multiplied in the gripper
    # tip's own local frame). All ranges are 0 now (fixed start, see the center below).
    random_target_bias_xyz_range: tuple[float, float, float] = (0.025, 0.025, 0.0)   # +-2.5 cm in x and y, z fixed (2026-11-25, to cover the measured mobile-base error; 2026-11-18 it was +-1 cm, before that +-2 cm)
    # meters, (x, y, z), CHASSIS frame: the CENTER of the draw, each axis sampled in
    # [center - r, center + r]. With the ranges above all 0 this is a FIXED start offset
    # (no randomization): every reset lands exactly here. x -0.037 (chassis x; jig y =
    # -chassis x, and the nominal start sits at jig y of about -0.037, so this puts the
    # start near jig y 0); y 0; z 0 since 2026-11-18 (it was +0.02 = 2 cm above the demonstration; jig z = -chassis z).
    # 2026-11-18: x and y centers are 0 (x was -0.037 for the old jig position); z center is -0.02 m (chassis -Z = down): the new
    # demonstration ends 4 cm above the successful insertion pose, so every reset starts about 2 cm above it, plus the random x/y/yaw draw.
    # Earlier random draws (2026-10-13..14) used ranges x/y +-0.01 and yaw +-5 deg around this
    # center. Measure the real start with tests/reset_robot.py --reset episode --iterations N.
    random_target_bias_xyz_center: tuple[float, float, float] = (0.0, 0.0, -0.02)   # 2026-11-18: z -2 cm (chassis -Z = down). The new demonstration ends 4 cm above the successful insertion pose, so the start is 2 cm above it.
    # radians, per-axis uniform in [-r, r] -- (roll, pitch, yaw), independently
    # settable. Unlike random_target_bias_xyz_range above, this is a GRIPPER-
    # TIP-LOCAL orientation tilt, not a chassis-frame rotation -- it reorients
    # the target IN PLACE (about the tip's own axes) with no effect on its
    # position; see ArmMovePhase.target_bias's docstring for why that
    # distinction matters (a chassis-frame rotation would instead also move
    # the position, pivoting it about the chassis's own origin). All 0 now (no
    # yaw randomization); roll/pitch are environment-owned (tilt hold) in "3D"/
    # "4D" mode and _sample_target_bias() masks them out regardless.
    random_target_bias_rpy_range: tuple[float, float, float] = (0.0, 0.0, math.radians(5))   # yaw (rotation about z) +-5 deg (kept 2026-11-18)
    # Seat calibration at the first reset of an actor process (real robot only; ON by default; PTR_SEAT_CALIBRATION=0 skips it, 1 forces it). On: the actor asks the operator to teleoperate the held object into the seat,
    # reads the Δ-corrected gripper-tip pose there, and from then on (this process only) (1) replaces the x, y, z of the EEF target (demonstrated_chassis_t_eef_target) by that seated position and (2) adds the same
    # offset, rotated into the chassis frame, to the center of the reset's target bias -- so the reset hovers above the physical seat and the pose features read zero at it, whatever error the mobile-base pose
    # estimation (Δ) or the grasp has this time. Same mechanism as place_large_cam (2026-11-25).
    seat_calibration_prompt: bool = True
    # Fixed (x, y) start offset in meters, CHASSIS frame, added to the center of the reset's target bias ONLY when no seated-object calibration is used (2026-11-25, Yan: 2 cm in x, 1 cm in y). With the seated check
    # the target is the seated position instead and this offset is not used. Set (0.0, 0.0) for none. It also shifts the center of the random draw around it.
    no_seat_xy_bias: tuple[float, float] = (0.02, 0.01)
    # Extra z offset in meters, CHASSIS frame (chassis -Z = down), added to the center of the reset's target bias ONLY when the random draw is OFF (eval with --norandom_reset, PTR_RANDOM_RESET=0), so a non-randomized start sits
    # 1 cm lower than the center of the random draw (2026-11-27, Yan). Training keeps the random draw on, so it does not see this. Set 0.0 for none.
    no_random_z_bias: float = -0.01

    def __post_init__(self):
        if self.reset_mode not in ("auto", "manual"):
            raise ValueError(
                f"reset_mode must be auto|manual, got {self.reset_mode!r}")
        if self.phase1_mode not in ("human", "heuristic"):
            raise ValueError(
                f"phase1_mode must be human|heuristic, got {self.phase1_mode!r}")
        if self.backoff_distance <= 0.0 or self.descent_distance <= 0.0:
            raise ValueError("backoff_distance and descent_distance must be > 0.")
        if len(self.random_target_bias_xyz_range) != 3:
            raise ValueError(
                "random_target_bias_xyz_range must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_range!r}")
        if len(self.random_target_bias_xyz_center) != 3:
            raise ValueError(
                "random_target_bias_xyz_center must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_center!r}")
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
    # frame's own orientation: 0.15*pi = 27 deg (2026-11-17; was 15 deg from 2026-11 until then).
    orientation_range: float = 0.15 * math.pi
    # Reward of a step whose commanded twist would leave this box (the env then holds that step instead; 2026-11-18, Yan).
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


STATE_RANGE_DEFAULT = PlaceStateRangeConfig()   # symmetric +-0.05 m cube, orientation +-27 deg (0.15*pi)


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
    """One-time bonus for getting the FIRST hole in (2026-11-19, Yan): the first step of an episode at which any single hole counts as inserted, the bonus ``reward`` (0.5) is paid once. A hole counts
    as inserted by the same rule as the success: its own classifier score >= ``threshold`` for ``window`` consecutive steps (the fusion reward's 0.85 and 5, a hold of 1 s at 5 Hz). Paid at most once per
    episode, so there is nothing to farm by pulling a peg out and putting it in again, and it adds nothing a hovering policy could collect more than once. The success (both holes in) still pays 1.0 and
    ends the episode, so a full insertion totals ``reward`` + 1.0 = 1.5 (success needs both holes to hold the rule, so the bonus has always been paid by the success step). Added on top of the sparse
    success reward, the out-of-range penalty and the alignment band. ``reward`` 0 = off."""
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
class PoseCalibrationNoiseConfig:
    """Random pose-offset augmentation of the LEARNER's batches (2026-11-19, Yan), so a policy trained with one mobile base (one jig-frame calibration) still works on another one, whose estimate of
    the jig frame is off by a different amount (about 2 cm and 5 deg). Every sampled transition gets ONE random offset (eps_x, eps_y, eps_yaw), ~ N(0, sigma) per axis, added to the x, y and yaw of
    BOTH its pose and its next pose: a calibration error is a fixed offset, so the move between the two stays exact (and a policy that only sees the current pose cannot tell a per-transition
    offset from a per-episode one). z and the rest of the state are untouched (the calibration error is planar; z is the insertion depth). The reward and the stored buffer stay as recorded and the
    robot acts on the clean pose, so the policy learns that the pose is only reliable to about sigma and has to find the last centimeter from contact and vision. Applied in the learner at every
    update (a fresh draw each time), after sampling, before the update; ``sigma_xy`` 0 and ``sigma_yaw_deg`` 0 = off."""
    sigma_xy: float = 0.0               # m, std of the x and y offset (was 0.01 = 1 cm; OFF 2026-11-25, Yan: new policy trained from scratch with only the larger random start range)
    sigma_yaw_deg: float = 0.0          # deg, std of the yaw offset (was 2.5; OFF 2026-11-25)

    def __post_init__(self):
        if self.sigma_xy < 0.0 or self.sigma_yaw_deg < 0.0:
            raise ValueError(f"sigmas must be >= 0, got {self.sigma_xy}, {self.sigma_yaw_deg}")

    @property
    def enabled(self) -> bool:
        return self.sigma_xy > 0.0 or self.sigma_yaw_deg > 0.0


POSE_CALIBRATION_NOISE_DEFAULT = PoseCalibrationNoiseConfig()   # 1 cm / 2.5 deg std


@dataclass(frozen=True)
class ProgressRewardConfig:
    """Potential-based progress reward from the success classifier's own per-hole scores (2026-11-19, Yan; re-added 2026-11-25 next to the first-hole bonus): phi(s) = min(A, B), the mean of its last ``smooth_steps`` raw values (the live success
    rule uses the same min). Added to every step that is in range: ``scale`` * (``gamma`` * phi(s') - phi(s)), with phi(s') = 1 on the success step. Summed over an episode the terms telescope to
    ``scale`` * (final phi - first phi), so the policy is paid for moving toward both holes being in and for nothing else: no stream of reward to hover on (staying put costs a small
    ``scale`` * (1 - gamma) * phi per step). A step held for leaving the state box gets no progress term (it keeps -0.1). Added on top of the success reward, the first-hole bonus, the out-of-range penalty and the alignment band.
    ``gamma`` must equal the learner's --discount (default 0.97). ``scale`` 0 = off. Needs the sparse fusion reward (reward 1.0 on success, else 0)."""
    scale: float = 0.0                  # was 0.5; OFF 2026-11-25 (Yan: depends on the classifier's raw scores, which are not accurate enough; new policy, larger start range only)
    smooth_steps: int = 3
    gamma: float = 0.97

    def __post_init__(self):
        if self.scale < 0.0:
            raise ValueError(f"scale must be >= 0, got {self.scale}")
        if self.smooth_steps < 1:
            raise ValueError(f"smooth_steps must be >= 1, got {self.smooth_steps}")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")


PROGRESS_REWARD_DEFAULT = ProgressRewardConfig()   # scale 0.5, mean of the last 3 min(A, B), gamma 0.97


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
    # contact_state_tcn.py --train-final (window 5, pose_diff twist, wrench only -- no pose input) on the 34 clips of
    # data/place_middle_cam/episodes/training_all_conditions/dataset (the augmented demos; trained 2026-11-17, leave-one-episode-out check next to it).
    # frozen=True for stage 1; stage 2 sets frozen=False. (place_small's encoder is NOT valid for this object.)
    warmstart="data/place_middle_cam/rl_models/contact_state_tcn_20261117_094519/contact_state_tcn_20261117_094942",
    frozen=True,
)


@dataclass(frozen=True)
class PolicyInputConfig:
    """Which input modalities the policy/critic see (envs/mmt_online_rl_place_middle_cam_env.py:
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
    n_cameras: int = 2              # hole A left wrist, hole B right wrist (the reward's two crops)
    camera_feat_dim: int = 512      # ResNet18 global-average-pooled feature (pool="attention" / "fixed_map" use 256: set it in their preset)
    camera_proj_dim: int = 64       # per-camera learned Dense before the TCN
    vision_embed_dim: int = 30      # vision latent, same size as CONTACT_EMBED_DIM
    # The contact and vision heads learn at this fraction of the critic's learning rate (they are
    # trained by the critic loss only -- the actor reads them through stop_gradient). Has no effect
    # on a frozen head.
    encoder_lr_scale: float = 0.1
    # Directory written by rewards/place/vision_encoder_pretrain.py (vision_encoder.msgpack): the
    # vision head starts from these weights instead of a random init. None = random init.
    vision_warmstart: str | None = None
    # JOINT F/T + vision encoder (2026-11-18): ONE causal TCN over [F/T tick, camera features] per tick replaces BOTH the contact TCN and the vision head. Needs use_ft, use_vision and pool="resnet_tcn"
    # (it was trained on the ResNet18 global-average features of the reward's two crops) and vision_window == the 5-tick contact window. ``joint_warmstart`` = the folder written by
    # exps/.../vision_color_cue/train_tcn_heads_newjig.py (joint_encoder.msgpack + the F/T z-score scaler.pkl). joint_frozen=True: a fixed feature extractor (no gradient, weights never change).
    # Scale the relative-pose block inside the encoder (2026-11-19): x, y, z become (value - box centre) / box half-width of STATE_RANGE_DEFAULT (the wall = +-1), yaw sin / sin(orientation_range) and
    # (cos - 1) / (1 - cos(orientation_range)) (the 27 deg wall = +-1 / -1). Raw, the whole +-5 cm box is only +-0.05 next to F/T and camera features of size 1, so the networks could hardly see where the
    # box wall is and kept pushing into it (10k-step run: over half of the policy's steps out of range). Same state layout and size; False = the old raw pose (needed to evaluate checkpoints trained before this).
    pose_normalize: bool = True
    joint: bool = False
    joint_embed_dim: int = 60
    joint_channels: int = 64
    joint_warmstart: str | None = None
    joint_frozen: bool = True
    # How the camera tokens become the per-camera vector (only read when use_vision):
    #   "frozen":    the reward's frozen attention makes the vector on the ACTOR (FusionRewardConfig.policy_pool); the vector window sits in the flat state, plain replay buffer.
    #   "attention": the pooler is part of the agent and TRAINED (critic loss, encoder_lr_scale); tokens are in the observation (vision_A / vision_B), TokenReplayBuffer. Starts from the reward's
    #                attention (attention_run_dir) and the vision head vision_warmstart. No position information.
    #   "fixed_map": SERL SpatialLearnedEmbeddings pooler, random init, trained like "attention" (vision_warmstart is NOT loaded: it was fitted to attention features).
    #   "resnet_tcn": no pooler and no attention: the frozen ResNet18 global-average feature (layer4 on the reward's own crops, 512 per camera: hole A left wrist, hole B right wrist) goes straight into
    #                the TCN head; the feature window sits in the flat state, plain replay buffer. Needs n_cameras=2, camera_feat_dim=512 and a head trained on those features (vision_warmstart,
    #                exps/.../vision_color_cue/train_resnet_tcn_head.py). Replaces the old "avg" pooler.
    pool: str = "resnet_tcn"        # the default vision input: ResNet18 global-average feature -> TCN head
    token_grids: tuple = ((14, 14), (18, 14))     # token grid of hole A's and hole B's camera crop (the reward run's config.json "token_grid"); checked against it at env start
    token_dim: int = 256                          # ResNet18 layer3 channels
    attention_run_dir: str = "data/vision_color_cue/fused_frozen_attn/resnet18/middle"   # holeA.pt / holeB.pt = the attention warm start

    def __post_init__(self):
        if self.pool not in ("frozen", "attention", "fixed_map", "resnet_tcn"):
            raise ValueError(f"pool must be frozen|attention|fixed_map|resnet_tcn, got {self.pool!r}")
        if self.pool == "resnet_tcn" and (self.n_cameras, self.camera_feat_dim) != (2, 512):
            raise ValueError(f"pool=resnet_tcn needs n_cameras=2 and camera_feat_dim=512 (ResNet18 global-average feature of the reward's two crops), got {self.n_cameras} x {self.camera_feat_dim}")
        if self.pool in ("attention", "fixed_map") and len(self.token_grids) != self.n_cameras:
            raise ValueError(f"token_grids needs one grid per camera ({self.n_cameras}), got {self.token_grids!r}")
        if self.vision_window < 1:
            raise ValueError(f"vision_window must be >= 1, got {self.vision_window}")
        if self.joint:
            if not (self.use_ft and self.use_vision and self.pool == "resnet_tcn"):
                raise ValueError("joint=True needs use_ft=True, use_vision=True and pool='resnet_tcn' (the joint encoder reads both the contact window and the ResNet feature window)")
            if self.vision_window != 5:
                raise ValueError(f"joint=True needs vision_window == the 5-tick contact window, got {self.vision_window}")
            if not self.joint_warmstart:
                raise ValueError("joint=True needs joint_warmstart (the trained joint encoder folder): the encoder is a pretrained feature extractor")
        if not 0.0 < self.encoder_lr_scale <= 1.0:
            raise ValueError(f"encoder_lr_scale must be in (0, 1], got {self.encoder_lr_scale}")


# Policy input. DEFAULT = the TCN setup: frozen ResNet18 global-average features of the reward's two crops -> the TCN head (pool="resnet_tcn", plain replay buffer, 2 x 512 per tick, 5-tick window). Stage 1 and 2
# (frozen / unfrozen contact TCN) run WITHOUT vision (use_vision=False); stage 3 sets use_vision=True. The attention and SERL fixed-map arms are options with trained poolers on tokens (TokenReplayBuffer).
# Option, not the default: the attention arm (pool="attention", trained pooler on tokens, TokenReplayBuffer); to run it set POLICY_INPUT_DEFAULT = dataclasses.replace(POLICY_INPUT_ATTENTION, use_vision=True).
POLICY_INPUT_ATTENTION = PolicyInputConfig(
    use_vision=False, pool="attention",
    n_cameras=2, camera_feat_dim=256, vision_window=5,
    vision_warmstart="data/place_middle_cam/rl_models/vision_encoder_attn_w5_20261117_094909")

# The DEFAULT vision arm ("resnet_tcn"): frozen ResNet18 global-average features of the reward's two crops (hole A left wrist, hole B right wrist, 512 each) -> TCN head, plain replay
# buffer. vision_warmstart = the head trained on the 31 augmented training_all_conditions demos (final fit, no LOEO) by train_resnet_tcn_head.py (held-out: hole A 99.3%, hole B 86.1%, whole task 95.2%).
POLICY_INPUT_RESNET_TCN = PolicyInputConfig(
    use_vision=True, pool="resnet_tcn", n_cameras=2, camera_feat_dim=512, vision_window=5,
    vision_warmstart="data/place_middle_cam/rl_models/vision_encoder_resnet_w5_20261117_162424")

# The JOINT arm (2026-11-18): F/T + the two ResNet18 camera features in ONE frozen 5-tick TCN -> 60-d embedding (+ the relative pose), replacing the contact TCN and the vision head. Trained by
# train_tcn_heads_newjig.py on the previous 31 augmented demos + 14 new-jig demos (held-out new-jig episodes 004/006/013: hole A 98.0%, hole B 93.9%, whole 98.0%; live rule trips 3-6 frames after the label).
# The state is the same as "all inputs" (contact window + pose + vision window); only the encoder differs.
POLICY_INPUT_JOINT = PolicyInputConfig(
    use_ft=True, use_vision=True, pool="resnet_tcn", n_cameras=2, camera_feat_dim=512, vision_window=5,
    joint=True, joint_embed_dim=60, joint_channels=64, joint_frozen=True,
    joint_warmstart="data/new_jig_table/place_middle_cam/rl_models/joint_tcn_w5_20261118_212912")

# Active setup = STAGE 1 (tag place_middle_cam_ftfrozen): the frozen contact TCN (ENCODER_DEFAULT sets its warm start and frozen flag) + the relative pose, no vision. The JOINT arm above is available but NOT
# active: to use it set POLICY_INPUT_DEFAULT = POLICY_INPUT_JOINT (the state grows from 1235 to 6355 numbers, so it needs its own checkpoint folder and replay buffer).
# Other setups: stage 2 = ENCODER_DEFAULT.frozen=False; stage 3 with the separate heads = POLICY_INPUT_RESNET_TCN.
POLICY_INPUT_DEFAULT = POLICY_INPUT_JOINT   # 2026-11-19: next run = frozen joint F/T + vision TCN (state 6355). Stage 1 (tag place_middle_cam_ftfrozen): dataclasses.replace(POLICY_INPUT_RESNET_TCN, use_vision=False)


# Fraction of the raw teleop velocity ceiling (0.125 m/s, 0.2 rad/s per axis; robot_config.py) that
# is this task's maximal action speed: MAX_SPEED = 0.125 * 0.2 = 0.025 m/s and MAX_ANGULAR_SPEED =
# 0.2 * 0.2 = 0.04 rad/s. The shared robot_config.TELEOP_MAX_VELOCITY_FRACTION is 0.2 (the value the
# other tasks use). History: 0.1 from 2026-10-27, 0.2 on 2026-10-29, 0.1 again, 0.2 on 2026-10-31 for the
# compliant-gain robustness experiment. The robot's teleop must use the same fraction (teleop_module's
# max_velocity_fraction, or the visualizer Teleop window's
# slider), or intervention actions are normalized by the wrong scale.
TELEOP_VELOCITY_FRACTION = 0.2


# mmt_zebase git tag holding the controller gains place_middle_cam is run with. Moving the tag is how
# you deliberately accept new gains. The tag does not exist yet (2026-11-16: the gains are still being
# tested with tests/task_gain_eval.py, which skips the check); create it when the test gains are final.
ZEBASE_GAINS_TAG = os.environ.get("PTR_ZEBASE_GAINS_TAG", "ptr-place_middle_cam-gains")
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
            f"mmt_zebase gains in {root} differ from git tag {tag} (the ones place_middle_cam "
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
    ``6D``: policy ``[vx, vy, vz, wx, wy, wz]``; original unrestricted full
      twist, with no environment-owned orientation correction.
    """
    mode: str = "3D"
    fixed_downward_speed: float = -0.01  # m/s in chassis Z; used only in 3D
    orientation_hold_gain: float = 2.0   # 1/s; used only in 3D/4D
    max_orientation_hold_rate: float = 0.04  # rad/s; used only in 3D/4D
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
    # Calibrated so the untrained policy's INITIAL mean Z-velocity roughly
    # matches this task's old "3D" fixed_downward_speed (-0.01 m/s), i.e.
    # solve tanh(z_bias_init) * MAX_SPEED = fixed_downward_speed for
    # MAX_SPEED = 0.025 m/s (mmt_online_rl_place_env.py):
    #   z_bias_init = arctanh(-0.01 / 0.025) = arctanh(-0.4) ~= -0.4236
    z_bias_init: float = -0.4236

    def __post_init__(self):
        if self.mode not in ("3D", "4D", "6D"):
            raise ValueError(
                f"Place action mode must be 3D|4D|6D, got {self.mode!r}")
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
