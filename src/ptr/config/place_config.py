#!/usr/bin/env python3
"""Tunable PlaceSuccessClassifier + PlaceEnv reset parameters -- single source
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

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PlaceRewardConfig:
    # checkpoint_path: str | None = "data/place/runs/stateful_gru_wrench_enc_20260821_170738/model_final.pt"
    checkpoint_path: str | None = "data/place/runs/stateful_gru_wrench_enc_20260910_112245/model_final.pt"
    device: str = "cpu"                  # torch device; reward is tiny, GPU stays JAX's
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
    # matches PlaceEnv's own MAX_FORCE_N/MAX_TORQUE_NM safety-latch thresholds, so
    # "bar full" reads as "at the edge of the safety limit".
    force_max: float = 30.0              # |F| (N) that fills the force bar
    torque_max: float = 15.0             # |T| (N*m) that fills the torque bar

    def __post_init__(self):
        if self.reward_mode not in ("sparse", "dense"):
            raise ValueError(
                f"reward_mode must be sparse|dense, got {self.reward_mode!r}")


DEFAULT = PlaceRewardConfig()


@dataclass(frozen=True)
class PlaceResetConfig:
    """PlaceEnv._reset_robot(): reach a valid episode-start state -- gripper/
    object clear of contact, base+arm homed -- before each episode.
    """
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
    episode_reset_wait_seconds: float = 9.0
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
    # tip's own local frame). Z is left at 0 regardless -- 3D/4D's fixed/
    # learned Z is not what this initial-configuration randomization is
    # targeting, and _sample_target_bias() masks Z out for "3D" mode anyway
    # (see that method's docstring).
    random_target_bias_xyz_range: tuple[float, float, float] = (0.01, 0.02, 0.0)
    # radians, per-axis uniform in [-r, r] -- (roll, pitch, yaw), independently
    # settable. Unlike random_target_bias_xyz_range above, this is a GRIPPER-
    # TIP-LOCAL orientation tilt, not a chassis-frame rotation -- it reorients
    # the target IN PLACE (about the tip's own axes) with no effect on its
    # position; see ArmMovePhase.target_bias's docstring for why that
    # distinction matters (a chassis-frame rotation would instead also move
    # the position, pivoting it about the chassis's own origin). Only yaw is
    # nonzero here -- roll/pitch are environment-owned (tilt hold) in "3D"/
    # "4D" mode and _sample_target_bias() masks them out regardless.
    random_target_bias_rpy_range: tuple[float, float, float] = (0.0, 0.0, math.radians(8))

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
        if len(self.random_target_bias_rpy_range) != 3:
            raise ValueError(
                "random_target_bias_rpy_range must have exactly 3 elements "
                f"(roll, pitch, yaw), got {self.random_target_bias_rpy_range!r}")


RESET_DEFAULT = PlaceResetConfig()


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
    warmstart="data/place/runs/contact_state_tcn_20260831_170901",
    frozen=True,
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
