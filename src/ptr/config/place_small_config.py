#!/usr/bin/env python3
"""Tunable PlaceSuccessClassifier + PlaceSmallEnv reset parameters -- single source
of truth.

Scope: PLACE-ONLY tuning, edited directly here rather than exposed as CLI
flags or env/task constructor kwargs -- edit those files to
change behavior. Four dataclasses:
  * PlaceRewardConfig -- PlaceSuccessClassifier reward tuning.
  * PlaceResetConfig  -- PlaceSmallEnv's reset-phase-1 contact-clearing step (see
    envs/mmt_online_rl_place_small_env.py::PlaceSmallEnv._reset_phase1()) -- a design
    specific to place (no other task has this concept), so it lives here
    rather than in the shared MmtEnvConfig. NOTE: as of the arm_move_phases
    reset redesign, _reset_phase1() is no longer called automatically under
    reset_mode="auto" (PlaceSmallEnv.RESET_ARM_MOVE_PHASES's first phase, a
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
from dataclasses import dataclass

from pathlib import Path


@dataclass(frozen=True)
class PlaceRewardConfig:
    # checkpoint_path: str | None = "data/place_small/runs/stateful_gru_wrench_enc_20260821_170738/model_final.pt"
    checkpoint_path: str | None = "data/place_small/runs/stateful_gru_wrench_enc_20260910_112245/model_final.pt"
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
    reward_mode: str = "dense"          # "sparse" | "dense"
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
    # matches PlaceSmallEnv's own MAX_FORCE_N/MAX_TORQUE_NM safety-latch thresholds, so
    # "bar full" reads as "at the edge of the safety limit".
    force_max: float = 30.0              # |F| (N) that fills the force bar
    torque_max: float = 15.0             # |T| (N*m) that fills the torque bar

    # Opt-in geometric reward shaping -- blends a position+yaw distance-to-
    # jig-origin term into the classifier's own dense reward (see
    # envs/mmt_online_rl_place_small_env.py::PlaceDistanceShapedReward for the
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
class PlaceResetConfig:
    """PlaceSmallEnv._reset_robot(): reach a valid episode-start state -- gripper/
    object clear of contact, base+arm homed -- before each episode.
    """
    # -- Object-specific reset targets --------------------------------------
    # Named kFrame map annotations (mmt_zebase site's locations_map.json) the
    # ONE-TIME base positioning (PlaceSmallEnv.reset_base_to_start()) drives to:
    # first the coarse reset_approach_base_frame, then reset_final_base_frame
    # repeated NUM_FINAL_APPROACH_ATTEMPTS times in a row for precision (see
    # that method's own docstring for the empirical rationale -- a single
    # attempt isn't accurate enough on real hardware).
    reset_approach_base_frame: str = "small_insertion_approach"
    reset_final_base_frame: str = "small_insertion_init"
    # kObject map annotation for the part held in the gripper for the whole
    # run (see mmt_online_rl_place_small_env.py's module docstring: engaged
    # manually once, before training starts).
    grasped_object_name: str = "small_metal_object"
    # Demonstration file (under task_assets_path/demonstrations_yan) for the
    # "demonstration" phase's arm_move_phases mechanism (mmt_zebase's
    # PtrTaskOnlineRl task).
    demonstration_name: str = "demonstration-right_arm-small_metal_object-20261201T171056.json"   # 2026-12-01 17:10: re-recorded with the head looking at the jig table (jig cloud covers both halves of the table), arm in the mapping posture for the jig cloud, base unmoved, ~3.5 cm above the seat (replaces ...T150535, ...T143527; before that ...20260827T144757.json)
    # Named posture (mmt_zebase config/<robot>/common/postures.json) that reset_base_to_start()'s
    # planned move takes the arms/lift to. The per-episode reset has NO planned move any more (2026-12-01).
    # 2026-12-01: "ptr_top_down_right_only" (as place_middle/place_large) -- same
    # lift/head/right-arm joints as "ptr_top_down", but the LEFT arm is parked out of
    # the way instead of mirroring the right one (was "ptr_top_down" in the v9 run).
    reset_posture_name: str = "ptr_top_down_right_only"
    # Successful-insertion gripper-tip pose (x, y, z, roll, pitch, yaw; m/rad),
    # in the Δ-corrected DEMONSTRATED-CHASSIS frame -- captured via
    # tests/print_target_jig_pose.py while mobile_base_calibration_valid is
    # true (see that script's module docstring for why the Δ correction is
    # required, not a raw chassis_T_gripper_tip reading). This is the ground-
    # truth reference mmt_online_rl_place_small_env.py's assemble_state()/
    # _within_state_range()/the distance-shaped reward all measure against.
    demonstrated_chassis_t_eef_target: tuple[float, float, float, float, float, float] = (
        0.6966, -0.2966, 0.9676, -3.0841, -0.0401, -1.7017)
    # 2026-12-01 (17:08, object seated, new demonstration being recorded with the jig-table cloud): raw chassis_T_right_gripper_tip from
    # tests/print_target_jig_pose.py (three identical reads; the base is not moved between this reading and the demonstration's
    # "Collect Place Parameters", so the demonstrated chassis = this chassis and the true Δ ~ 0). Angles from 0.1 deg readings.
    # Previous (15:04): (0.6977, -0.2988, 0.9735, -3.1399, 0.0052, -1.6703); 14:37: (0.6972, -0.2983, 0.9736, -3.1381, -0.0122, -1.6772);
    # old table, v9: (0.6728, -0.2686, 0.9736, -3.08399679, -0.08203047, -1.65980812)
    # 2026-12-01 (15:05, object seated): raw chassis_T_right_gripper_tip read with tests/print_target_jig_pose.py. The base had not moved since demonstration
    # ...20261201T143527 was recorded (the seated pose matched the 14:33 reading to 0.5 mm), so the demonstrated chassis = this chassis and the true Δ ~ 0;
    # the calibration's own Δ then read (+1.4, +0.6, -0.6) cm, yaw +0.9 deg, i.e. calibration noise, so the Δ-corrected "TARGET JIG-POSE" line
    # (0.6806, -0.3039, 0.9823, -3.1399, -0.0070, -1.6860) was NOT used. Angles from 0.1 deg readings.
    # Earlier today (14:33 reading): (0.6972, -0.2983, 0.9736, -3.1381, -0.0122, -1.6772); old table, v9: (0.6728, -0.2686, 0.9736, -3.08399679, -0.08203047, -1.65980812)

    # "auto": run phase1_mode (below) to clear contact, then reset_base_arm()'s
    #   automated home motion, then reset_settle_seconds -- PlaceSmallEnv's normal,
    #   semi-automated reset (see PlaceSmallEnv._reset_robot()).
    # "manual": skip ALL of the above -- the operator repositions the arm/base/
    #   object by hand (teleop) between episodes and confirms once ready, via
    #   PlaceSmallEnv._reset_manual(). Nothing here talks to mmt_zebase at all. Use
    #   before phase1's heuristic lift or reset_base_arm's automated homing are
    #   trusted on real hardware, or whenever full manual control is wanted.
    reset_mode: str = "auto"   # "auto" | "manual"
    # PlaceSmallEnv._reset_phase1(): get the gripper/object CLEAR of contact BEFORE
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
                                            # PlaceSmallEnv's own MAX_SPEED (TELEOP_MAX_TRANSLATION_
                                            # VELOCITY * 0.5), same speed scale as a policy action
    phase1_max_duration: float = 10.0      # safety-cap duration (s) in case contact
                                            # resistance slows the actual displacement well
                                            # below commanded speed -- ALWAYS enforced, even
                                            # when the lift-distance stop is also set.

    # Fixed wait after the per-episode reset_base_arm() call in
    # PlaceSmallEnv._reset_robot() -- an override of cfg.online_rl_reset_wait_seconds
    # (25s), which stays sized for the much heavier ONE-TIME full base+arm
    # reset_base_to_start(). RESET_ARM_MOVE_PHASES is arm-only with no base
    # motion, so it finishes faster -- empirically timed in loopback. No live
    # completion signal exists to poll instead (see reset_base_arm()'s
    # docstring) -- re-tune this if you see races (settling/reward-baseline
    # capture starting before the robot's actually done). Also read by offline
    # tools (e.g. generate_reward_replay_video.py) that simulate the training
    # loop's episode/reset segmentation over a continuous demo recording --
    # kept here (not a local constant in mmt_online_rl_place_small_env.py) so both
    # stay in sync automatically.
    episode_reset_wait_seconds: float = 9.0
    # Fixed wait for a reset whose "demonstration" phase also requests mobile-
    # base calibration (see mmt_online_rl_place_small_env.py::_arm_move_phases_for_reset())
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
    # the non-calibrating field above. 45s (was 30s): on tzkmc0003 the robot
    # paused for a few seconds after phase 1 and 30s was too short.
    episode_reset_wait_seconds_with_calibration: float = 45.0

    # Whether the per-episode "demonstration" phase's mobile-base calibration
    # (see envs/mmt_online_rl_env.py::ArmMovePhase.perform_mobile_base_calibration)
    # runs every episode, or only once per base placement -- reused via
    # mmt_zebase's process-wide cache (and PlaceSmallEnv._base_calibration_pending
    # on this side) for every later episode. Only meaningful when
    # reset_mode == "auto". The mobile base is fixed for the whole online-RL
    # run (see reset_base_to_start()), so a single calibration right after
    # the base is positioned is normally enough; True costs the camera-sweep
    # time (a few seconds) on EVERY episode -- only set it if the base or jig
    # can actually move mid-run and recalibration is genuinely needed.
    calibrate_every_episode: bool = False

    # Domain-randomize the per-episode "demonstration" phase's final target
    # (see envs/mmt_online_rl_env.py::ArmMovePhase.target_bias and
    # mmt_online_rl_place_small_env.py::_arm_move_phases_for_reset(), which draws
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
    # tip's own local frame). Z is left at 0 regardless -- 3D/4D's fixed/
    # learned Z is not what this initial-configuration randomization is
    # targeting, and _sample_target_bias() masks Z out for "3D" mode anyway
    # (see that method's docstring).
    random_target_bias_xyz_range: tuple[float, float, float] = (0.025, 0.025, 0.015)   # 2026-12-01: x, y +-2.5 cm; z +-1.5 cm around the +4.5 cm center below = 3 to 6 cm above the seat (was +-1 cm, +-1 cm, 0)
    # radians, per-axis uniform in [-r, r] -- (roll, pitch, yaw), independently
    # settable. Unlike random_target_bias_xyz_range above, this is a GRIPPER-
    # TIP-LOCAL orientation tilt, not a chassis-frame rotation -- it reorients
    # the target IN PLACE (about the tip's own axes) with no effect on its
    # position; see ArmMovePhase.target_bias's docstring for why that
    # distinction matters (a chassis-frame rotation would instead also move
    # the position, pivoting it about the chassis's own origin). Only yaw is
    # nonzero here -- roll/pitch are environment-owned (tilt hold) in "3D"/
    # "4D" mode and _sample_target_bias() masks them out regardless.
    random_target_bias_rpy_range: tuple[float, float, float] = (0.0, 0.0, math.radians(5))   # 2026-12-01: yaw +-5 deg (was +-8 deg in the v9 run)
    # Seat calibration at the first reset of a process (real robot only; ON by default; PTR_SEAT_CALIBRATION=0 skips it, 1 forces it; ported from place_middle_cam / place_large_cam 2026-12-02). On: the env asks the operator to
    # teleoperate the held object into the seat and type 'yes', reads the Δ-corrected tip pose there, and from then on (this process only) (1) replaces the x, y, z of the EEF target (demonstrated_chassis_t_eef_target) by that
    # seated position, so the jig frame and the center of the state box are the true seat, and (2) adds the same offset, rotated into the chassis frame, to the center of the reset's target bias. Needs a valid mobile-base calibration.
    seat_calibration_prompt: bool = True
    # Reset without a demonstration: from the pose read at the seat prompt go up 5 cm, then straight to the start (seat + random x, y, yaw bias, same height as the seat) with position commands. PTR_SEAT_POSE_RESET=0/1 overrides;
    reset_to_seat_pose: bool = False
    # Lift joint position (m) the seat-pose reset moves the lift to, before the tip goes to the start: the lift value of the posture ptr_top_down_right_only (mmt_zebase config/tzkm/common/postures.json). None = leave the lift where it is.
    seat_reset_lift_position: float | None = 0.6
    # meters, CHASSIS frame (x forward, y left, z up): FIXED start offset added to the reset's target bias on EVERY reset (also when the random draw is off); the random draw above is
    # around this center, i.e. each start is uniform in [center - r, center + r]. 2026-12-01: all 0 (a -2 cm x center, negative x = backwards in the chassis frame, was tried and removed).
    random_target_bias_xyz_center: tuple[float, float, float] = (0.0, 0.0, 0.045)   # 2026-12-01: +4.5 cm in chassis z (up): the start is 3 to 6 cm above the demonstrated (SEATED) pose, above the height where the jig first touches the object (median 2.4 cm, up to 5.2 cm in the 2026-08-21 clips); the demonstration must be recorded seated

    def __post_init__(self):
        if self.reset_mode not in ("auto", "manual"):
            raise ValueError(
                f"reset_mode must be auto|manual, got {self.reset_mode!r}")
        if self.phase1_mode not in ("human", "heuristic"):
            raise ValueError(
                f"phase1_mode must be human|heuristic, got {self.phase1_mode!r}")
        if len(self.random_target_bias_xyz_center) != 3:
            raise ValueError(
                "random_target_bias_xyz_center must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_center!r}")
        if len(self.random_target_bias_xyz_range) != 3:
            raise ValueError(
                "random_target_bias_xyz_range must have exactly 3 elements "
                f"(x, y, z), got {self.random_target_bias_xyz_range!r}")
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
    """The per-step twist-safety box PlaceSmallEnv._within_state_range() enforces, in the
    EEF-TARGET frame (lo <= predicted gripper-tip position <= hi, per axis; meters),
    plus the max orientation deviation. THE single definition: the env reads it, and so
    do the lightweight live viewers (tests/pose_action_viewer_while_learning.py) that
    must not import the env (jax/flax)."""
    position_lo: tuple[float, float, float] = (-0.05, -0.05, -0.05)
    position_hi: tuple[float, float, float] = (0.05, 0.05, 0.05)
    # Max rotation (rad, per axis of the relative rotation vector) from the eef-target
    # frame's own orientation. 0.15*pi (~27 deg) leaves a margin short of a half turn.
    orientation_range: float = 0.15 * math.pi

    def __post_init__(self):
        if len(self.position_lo) != 3 or len(self.position_hi) != 3:
            raise ValueError("position_lo/position_hi must each have 3 elements (x, y, z).")
        if any(lo > hi for lo, hi in zip(self.position_lo, self.position_hi)):
            raise ValueError(f"position_lo {self.position_lo} must be <= position_hi "
                             f"{self.position_hi} on every axis.")
        if self.orientation_range <= 0.0:
            raise ValueError(f"orientation_range must be > 0, got {self.orientation_range}")


# 2026-12-01: x, y +-5 cm; z from 8 cm ABOVE the seat (-0.08: above the seat is NEGATIVE z in this frame, whose z axis points down) to 2 cm below it (+0.02). The random start is 3 to 6 cm above the
# seat, and a calibration error of 1-2 cm in z can add to that, so the old symmetric +-5 cm cube would hold (zero the twist of) every start above 5 cm for ever. The pose normalization uses the
# same box (z centre -0.03, half-width 0.05), so its wall stays +-1. The v9 box was the +-0.05 m cube.
STATE_RANGE_DEFAULT = PlaceStateRangeConfig(position_lo=(-0.05, -0.05, -0.08), position_hi=(0.05, 0.05, 0.02))


# Scale the relative-pose block of the policy state inside the encoder (2026-12-01, same as the tzkm0004 place configs and PolicyInputConfig.pose_normalize of the cam configs):
# x, y, z -> (value - box centre) / box half-width of STATE_RANGE_DEFAULT (the wall = +-1), yaw sin / sin(orientation_range) and (cos - 1) / (1 - cos(orientation_range)). Same state layout and
# size; False = the raw pose (needed to evaluate older checkpoints such as place_small v9, which was trained on the raw pose).
POSE_NORMALIZE = True

# Add the MEASURED tip velocity (the finite difference of the sensed tip pose between two control ticks, in the target frame, NOT the commanded twist) to the policy state, next to the pose:
# (vx, vy, vz, yaw rate) for 4D, divided by the maximum speeds inside the encoder (MAX_SPEED, MAX_ANGULAR_SPEED), so the values are about +-1. A constant offset of the pose reading (the calibration
# error) does not change the velocity. False = the state without it.
VELOCITY_FEATURE = False

# 2026-12-02 (Yan): express the pose block RELATIVE TO THE EPISODE'S START POSE (HIL-SERL style): x, y, z -> p_t - p_0 and yaw -> wrap(yaw_t - yaw_0) as [sin, cos]. The start pose is the first sensed
# pose after the reset. Then a constant error of the jig-frame estimate (the calibration error) cancels in the pose block, and in training the random start around the true seat plays the same role
# as the calibration error at deployment: the policy must find the hole from contact. The safety box (STATE_RANGE_DEFAULT) stays ABSOLUTE in the jig frame (origin = the seated pose).
POSE_RELATIVE_TO_START = True
# Half-widths (m) that scale the relative x, y, z to about +-1 inside the encoder (the centre is 0); the yaw uses the box's orientation_range. Used only with POSE_RELATIVE_TO_START and POSE_NORMALIZE.
RELATIVE_POSE_SCALE = (0.05, 0.05, 0.08)


@dataclass(frozen=True)
class PoseOffsetAugmentConfig:
    """Random pose-offset augmentation of the LEARNER's batches (2026-12-01, Yan): the design of place_middle_cam's PoseCalibrationNoiseConfig, with RANGES instead of a normal spread.
    Every sampled transition gets ONE random offset added to the x, y, z and yaw of BOTH its pose and its next pose (a calibration error is a fixed offset, so the move between the two stays
    exact, and the velocity block is untouched). The xyz offset is drawn uniformly inside a ball of radius ``radius_xyz`` (3 cm TOTAL over x, y and z, not 3 cm per axis); the yaw offset
    is uniform in +-``max_yaw_deg``. A fresh draw at every learner update, after sampling, before the update; the stored buffer, the reward and what the robot does stay as recorded.
    A policy that only sees the current pose cannot tell a per-transition offset from a per-episode one, so this is the same as giving every episode many noisy copies of its pose
    readings, without storing them. The policy learns that the pose is only reliable to about this much and has to find the last centimeters from contact and velocity.
    ``radius_xyz`` 0 and ``max_yaw_deg`` 0 = off."""
    radius_xyz: float = 0.03       # m
    max_yaw_deg: float = 5.0       # deg

    def __post_init__(self):
        if self.radius_xyz < 0.0 or self.max_yaw_deg < 0.0:
            raise ValueError(f"radius_xyz and max_yaw_deg must be >= 0, got {self.radius_xyz}, {self.max_yaw_deg}")

    @property
    def enabled(self) -> bool:
        return self.radius_xyz > 0.0 or self.max_yaw_deg > 0.0


# Off by default since 2026-12-02: with POSE_RELATIVE_TO_START the pose block has no calibration offset to randomize (set radius_xyz / max_yaw_deg > 0 to turn it back on for the absolute pose).
POSE_OFFSET_AUGMENT_DEFAULT = PoseOffsetAugmentConfig(radius_xyz=0.0, max_yaw_deg=0.0)


@dataclass(frozen=True)
class ContactStateEncoderConfig:
    """PlaceStateEncoder's contact-state TCN (envs/mmt_online_rl_place_small_env.py):
    whether to warm-start from a pretrained rewards/place/contact_state_tcn.py
    checkpoint, and whether to freeze it during RL fine-tuning. Two
    independent knobs -- neither implies the other (e.g. a frozen
    from-scratch encoder is a valid, if unusual, ablation). Read directly by
    envs/mmt_online_rl_place_small_env.py::PlaceStateEncoder -- no CLI flags, same
    convention as PlaceRewardConfig/PlaceResetConfig above.
    """
    # Path to a contact_state_tcn.py train_final run dir (containing
    # model_final.pt) to warm-start from, or None for a fresh (from-scratch)
    # init. The configured directory must also carry the matching scaler.pkl;
    # input-scaler integration is tracked separately from weight warm-start.
    warmstart: str | None = None
    frozen: bool = False
    # Number of consecutive control ticks the TCN sees; its receptive field is sized to cover them (5 ticks -> 1 block, 20 ticks -> 3 blocks).
    obs_window_len: int = 5
    # Size of the contact-state embedding the policy receives (the TCN's output).
    embed_dim: int = 30
    # Learning-rate multiplier for the TCN while it is trained online (frozen=False): the encoder is updated at lr_scale x the critic's rate
    # (training/mmt_online_rl.py::scale_encoder_learning_rates, through PlaceStateEncoder.param_lr_scales). 1.0 = the full rate.
    lr_scale: float = 1.0

    def __post_init__(self):
        if self.obs_window_len < 1 or self.embed_dim < 1:
            raise ValueError(f"obs_window_len and embed_dim must be >= 1, got {self.obs_window_len}, {self.embed_dim}")
        if self.lr_scale < 0.0:
            raise ValueError(f"lr_scale must be >= 0, got {self.lr_scale}")


# Encoder warm-start is per object-jig pair: this one was trained for place_small.
# 2026-12-01: a 20-tick window and a 120-number contact state, pretrained on the SAME demonstrations as the 5-tick TCN (data/place_small/episodes/2026-08-21; found by matching the saved
# scaler) with the finite-difference twist the live env feeds (the 5-tick run contact_state_tcn_20260831_170901 was trained on the logged twist), and updated online at 0.1x the critic's
# learning rate. The v9 setup: window 5, embed 30, frozen.
ENCODER_DEFAULT = ContactStateEncoderConfig(
    warmstart="data/place_small/runs/contact_state_tcn_20261201_180927",
    frozen=False,
    obs_window_len=20,
    embed_dim=120,
    lr_scale=0.1,
)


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
    # MAX_SPEED = 0.025 m/s (mmt_online_rl_place_small_env.py):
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
    envs/mmt_online_rl_place_small_env.py::bang_bang_attractor_action, which reads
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
    # Sequential reach (the default since 2026-12-01): the z command is held at 0 until BOTH |x| and |y| of
    # the tip in the jig/EEF-target frame are within ``xy_reach_tolerance``; x, y and yaw keep being corrected
    # the whole time, and z pauses again if x or y drifts out of the tolerance. False = the original behavior
    # (all axes at once). This default also applies wherever the bang-bang policy is the base/guide policy
    # (the residual and Jump-Start training scripts).
    xy_first: bool = True
    xy_reach_tolerance: float = 0.005   # m, jig-frame x AND y (sign chatter at 5 mm/s and 5 Hz is about 1 mm)

    def __post_init__(self):
        if self.xy_reach_tolerance < 0.0:
            raise ValueError(f"PlaceResidualConfig.xy_reach_tolerance must be >= 0, got {self.xy_reach_tolerance}")
        for name in ("xy_speed", "z_speed", "yaw_speed"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"PlaceResidualConfig.{name} must be >= 0, "
                                 f"got {getattr(self, name)} (direction is handled "
                                 f"separately via -sign(component), not by this sign).")


RESIDUAL_DEFAULT = PlaceResidualConfig()


