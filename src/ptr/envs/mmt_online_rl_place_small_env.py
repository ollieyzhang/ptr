#!/usr/bin/env python3
"""PlaceSmallEnv — MmtOnlineRlEnv specialized for the placing task.

Self-contained
env config + reward + state/action assembly, safety checks (state-range zero-out,
force/torque latch), and an F/T tare gate at construction. The reward
(rewards/place/place_success_classifier_state.py::PlaceSuccessClassifier) forwards
gripper-tip-frame twist + wrench through a pretrained StatefulGRU (see
rewards/place/insertion_gru.py, self-contained -- no libs/insertion_detection
dependency at runtime); several task-specific choices below are still
PLACEHOLDERS pending real-hardware validation -- each is flagged with a
comment. The gripper is engaged manually by the operator once before the run
starts and is never touched by reset() (see _reset_robot()) -- the episode
always starts pre-grasped.

State (see assemble_state): [contact_latent, pose] -- pose is the CURRENT
(unwindowed) gripper-tip pose (position + sign-continuous quaternion),
expressed in the EEF-TARGET frame rather than the raw chassis frame
(eef_target_T_gripper_tip = eef_target_T_chassis * chassis_T_gripper_tip, via
mobile-base calibration -- see _eef_target_T_chassis()/
DEMONSTRATED_CHASSIS_T_EEF_TARGET) so the observation stays invariant to
base-docking error across resets/runs;
pose alone already determines position/orientation for the goal-reaching
sub-problem, no history needed. contact_latent is a low-dimensional summary
of a fixed OBS_WINDOW_LEN-tick window of [measured twist, raw gripper-tip-
frame wrench], oldest-first -- the POMDP-over-history part: the admittance
controller's own filter state, the grasp's actual (possibly slipped) contact
geometry, and the wrench's within-tick shape are all hidden state a single
instantaneous reading can't recover, but a short window can. Together,
(pose, contact_latent) is treated as a Markovian state for the insertion
task. OBS_WINDOW_LEN=5 and the encoder architecture below were fixed via a
grouped-LOEO + train_final horizon/normalization sweep on
rewards/place/contact_state_tcn.py's offline-pretrained ContactStateTCN --
PlaceStateEncoder is a Flax port of that SAME architecture, warm-started from
its pretrained checkpoint. Whether RL then fine-tunes or freezes it is selected
by config/place_config.py::ENCODER_DEFAULT; the current configured experiment
uses the pretrained checkpoint with ``frozen=True``.

Fixed (contact/magnetic) gripper -> configurable arm-only policy action space,
plain SAC (see config/place_config.py::PlaceActionConfig): 3D learns X/Y +
chassis-Z yaw while the environment supplies fixed downward Z; 4D additionally
learns Z; both use a geometric two-DoF tilt hold. 6D is the original learned
full twist with no environment-owned orientation correction. In every mode,
raw twist+wrench history is compressed by the warm-startable contact-state
encoder described above before reaching the SAC policy and critic.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import pickle
import time
from collections import deque
from pathlib import Path
from typing import ClassVar

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from src.ptr.config import place_small_config as place_config
from src.ptr.config.robot_config import (
    TELEOP_MAX_ROTATION_VELOCITY, TELEOP_MAX_TRANSLATION_VELOCITY,
)
from src.ptr.envs.mmt_online_rl_env import (
    ArmMovePhase, MmtEnvConfig, MmtOnlineRlEnv, STATE_POSE_ROWS, ZZK_STATE_COLS,
    ZZK_STATE_ROWS, format_floats, _compose_rpy_poses, _invert_rpy_pose,
)
from src.ptr.envs.seat_pose_reset import SEAT_RESET_UP_METERS, reset_to_seat_pose, seat_pose_reset_enabled, seat_start_pose  # noqa: F401  (the last two names are used by the tests)
from src.ptr.rewards.base import SuccessReward
from src.ptr.rewards import reward_ipc as _reward_ipc
from src.ptr.rewards.place.contact_state_tcn import (
    CONTACT_EMBED_DIM, N_WRENCH_AXES, TWIST_DIM, WRENCH_EMBED_DIM,
    WRENCH_HIDDEN_CHANNELS, WRENCH_KERNEL_SIZE, WRENCH_POOL,
    WRENCH_SAMPLES_PER_STEP, _tcn_config_for_window,
)
from src.ptr.rewards.place.place_success_classifier_state import PlaceSuccessClassifier
from src.ptr.rewards.utils import wrench_sensor_to_gripper_tip

# Number of control ticks in the contact window (the TCN's horizon): set by place_small_config.ENCODER_DEFAULT.obs_window_len -- 20 since 2026-12-01 (the v9 setup used 5).
OBS_WINDOW_LEN = place_config.ENCODER_DEFAULT.obs_window_len

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Half-width (meters, per axis) of the twist-safety box centered on the
# construction-time EE position -- see _within_state_range(). Both the chassis
# frame (fixed base) and the place target (bolted to the table) are fixed, so
# the policy's state is the RAW/absolute gripper-tip pose (see assemble_state)
# rather than a target-relative offset; this constant is unrelated to that --
# it's a per-step safety bound, not a state-space bound. THE single position
# safety bound for place (the inherited MmtOnlineRlEnv._is_safe() workspace
# latch is disabled -- see workspace_lo/hi=None in PlaceSmallEnv.__init__'s
# MmtEnvConfig).
# From config/place_small_config.py::STATE_RANGE_DEFAULT (single source of truth, also read
# by the live viewers). _within_state_range() checks the per-axis box lo <= p <= hi (since 2026-12-01
# not necessarily a symmetric cube: z reaches 8 cm above the seat and 2 cm below it).
_STATE_RANGE_CFG = place_config.STATE_RANGE_DEFAULT
STATE_RANGE_LO = np.asarray(_STATE_RANGE_CFG.position_lo, np.float32)
STATE_RANGE_HI = np.asarray(_STATE_RANGE_CFG.position_hi, np.float32)
# One scalar scale for the optional distance-shaped reward (PlaceDistanceShapedReward, off by default): the x half-width, as before.
STATE_RANGE = float(_STATE_RANGE_CFG.position_hi[0])

# Max allowed rotation (radians, per axis of the relative rotation vector) away
# from the construction-time EE orientation -- see _within_state_range(). Unlike
# STATE_RANGE, this is specific to place (the pick task doesn't bound orientation);
# place needs it because insertion motion can meaningfully reorient the tool.
# 0.15*pi (~30deg) is a orientation margin, comfortably short of a half turn.
ORIENTATION_RANGE = _STATE_RANGE_CFG.orientation_range

# A literal all-zero twist gets special-cased by mmt_zebase's
# VelocityTrajectoryGenerator::Initialize() (velocity_trajectory_generator.cc):
# Twist3::IsApprox(Twist3()) against machine epsilon treats it as an explicit
# stop request, which decelerates to a full stop and marks the hybrid cartesian
# controller action complete -- the NEXT SetAction() then sees an action that
# completed (not one that was interrupted), which is a different, less-tested
# code path than the continuously-superseded-action path every other step
# takes. Perturbing one axis by something far above that epsilon (~1e-6 vs
# ~2.2e-16) and far below anything that causes real motion (5e-9 m per 5ms
# control tick) keeps the "hold position" steps (both the _expert_control latch
# and the per-step _within_state_range trip below) on the same live,
# continuously-driven action path as normal motion, instead of routing through
# mmt_zebase's explicit-stop handling. Placed on z (not x/y) since z is this
# task's insertion axis -- an epsilon here reads unambiguously as "the hold
# nudge", not as stray XY drift, if it ever shows up in a log.
_HOLD_TWIST_EPS = 1e-6  # m/s


def _hold_twist() -> np.ndarray:
    """Returns a twist that holds position without tripping mmt_zebase's
    exact-zero stop detection -- see _HOLD_TWIST_EPS's comment."""
    twist = np.zeros(6, np.float32)
    twist[2] = _HOLD_TWIST_EPS
    return twist

# Separate Unix socket address for the pose/action live debug viewer (see
# _maybe_publish_pose_action_frame() and tests/pose_action_viewer_while_
# learning.py) -- a DIFFERENT address than reward_ipc.DEFAULT_ADDRESS so this
# stream can run independently of (or alongside) the reward viewer; reuses
# reward_ipc's Publisher/Subscriber classes directly since they're already
# fully generic (any picklable dict payload), not reward-specific in
# behavior, only in name/docstring -- no need for a near-duplicate module.
POSE_ACTION_VIZ_ADDRESS = "/tmp/ptr_place_pose_action_viz.sock"

# Successful peg-insertion gripper-tip pose, in the DEMONSTRATED-CHASSIS frame
# -- captured ONCE by driving the end effector to a successful insertion
# configuration (with a valid mobile-base calibration active, i.e.
# mobile_base_calibration_valid) and reading tests/print_target_jig_pose.py's
# printed ">>> TARGET JIG-POSE" value.
#
# Replaces the annotation-based jig_target_T_chassis (still read from status
# elsewhere, kept, NOT removed) as the reference frame for
# assemble_state()/_within_state_range()/_maybe_publish_pose_action_frame()'s
# EEF_TARGET below -- real-world testing found manually placing the
# jig_target_name map annotation wasn't accurate enough for a usable success
# target. We can't reproduce the exact mobile-base docking used when the
# demonstration_name file's own place_target was recorded, so this constant is
# ALSO expressed relative to the demonstrated-chassis frame (not raw chassis)
# and combined with the LIVE chassis_T_demonstrated_chassis (Δ) at runtime --
# see _eef_target_T_chassis() -- exactly the same base-docking-error
# correction the demonstration-move reset target itself already needs.
#
# Captured via tests/print_target_jig_pose.py's printed ">>> TARGET JIG-POSE"
# (demonstrated_chassis_T_right_gripper_tip) -- see
# place_small_config.py::PlaceResetConfig.demonstrated_chassis_t_eef_target,
# the actual source of truth (this env file only converts it to an array).
DEMONSTRATED_CHASSIS_T_EEF_TARGET = np.asarray(
    place_config.RESET_DEFAULT.demonstrated_chassis_t_eef_target, np.float64)

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action's
# learned X/Y translation dims map to. Use the SpaceMouse teleop arm limit so
# the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 * 0.2 = 0.025 m/s
# Fixed chassis-frame Z velocity (m/s) for 3D mode. Negative Z is downward for
# the place setup (the reset contact-clearing move uses positive Z to lift).
# Read from place_config so the task's action settings have one source of truth.
FIXED_DOWNWARD_SPEED = place_config.ACTION_DEFAULT.fixed_downward_speed
# Maximal yaw rate (rad/s) the normalized [-1,1] yaw action maps to -- same
# source/reasoning as MAX_SPEED.
MAX_ANGULAR_SPEED = TELEOP_MAX_ROTATION_VELOCITY   # 0.2 * 0.2 = 0.04 rad/s

# Per-mode policy contracts. These tables are shared by denormalize_action,
# normalize_action, and PlaceSmallEnv's Gym action-space construction so dimensions,
# physical scaling, and intervention projection cannot silently disagree.
_ACTION_DIMS = {"3D": 3, "4D": 4, "6D": 6}
_ACTION_SCALES = {
    "3D": np.array([MAX_SPEED, MAX_SPEED, MAX_ANGULAR_SPEED], np.float32),
    "4D": np.array([MAX_SPEED, MAX_SPEED, MAX_SPEED, MAX_ANGULAR_SPEED], np.float32),
    "6D": np.array(
        [MAX_SPEED, MAX_SPEED, MAX_SPEED,
         MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED], np.float32),
}
# Full executed twist components retained when projecting a server-side
# intervention back onto each policy action manifold.
_INTERVENTION_COMPONENTS = {
    "3D": np.array([0, 1, 5]),       # [vx, vy, wz]
    "4D": np.array([0, 1, 2, 5]),    # [vx, vy, vz, wz]
    "6D": np.arange(6),              # full twist
}

# OBS_WINDOW_LEN imported above from contact_state_tcn.py -- MUST match that
# module's own value exactly (this env's assemble_state and PlaceStateEncoder
# below implement the same fixed-horizon [twist, wrench] windowing that
# module's offline pretraining used, and PlaceStateEncoder warm-starts from
# its checkpoint). The window length is place_config.ENCODER_DEFAULT.obs_window_len (the v9 setup
# used 5, fixed via a grouped-LOEO + train_final sweep over 5/10/15/20 with no clear accuracy gain
# from a longer window; 20 since 2026-12-01 with a larger, online-trained encoder).

# --- Reset frames/object/demonstration -- see PlaceSmallEnv.reset_base_to_start()
#     (ONE-TIME base positioning) and _reset_robot() (per-episode, arm-only). ---
# Two-stage one-time base positioning, identical to the per-episode
# version of this task's curriculum predecessor -- duplicated here
# rather than shared.
# Values are place_small_config.py::PlaceResetConfig's source of truth.
RESET_APPROACH_BASE_FRAME = place_config.RESET_DEFAULT.reset_approach_base_frame
RESET_FINAL_BASE_FRAME = place_config.RESET_DEFAULT.reset_final_base_frame

# Number of times reset_base_to_start() re-issues the final-approach DriveTo
# (to RESET_FINAL_BASE_FRAME) in a row. PLACEHOLDER: found empirically on real
# hardware that a single attempt isn't accurate enough -- RESET_FINAL_BASE_FRAME
# is the base pose every per-episode arm-only reset (_reset_robot(),
# RESET_ARM_MOVE_PHASES) assumes is fixed and exact for the rest of the run, so
# its precision matters far more than RESET_APPROACH_BASE_FRAME's (a coarse
# waypoint, not repeated). Each repeat starts from wherever the previous one
# actually landed -- much closer to the target than the first attempt (which
# starts from RESET_APPROACH_BASE_FRAME) -- so repeated short corrections
# converge tighter than trusting one long-distance DriveTo. The real fix is
# almost certainly in the navigation module's own accuracy, not here -- this
# is a workaround, not a substitute for that investigation. Re-tune (or
# remove, once navigation itself is fixed) if 3 isn't enough or is overkill.
NUM_FINAL_APPROACH_ATTEMPTS = 3

# kObject map annotation for the part held in the gripper for the whole run
# (see module docstring: engaged manually once, before training starts).
# Attached to the gripper tip for the duration of each episode's arm-move
# reset (see MmtOnlineRlEnv.reset_base_arm()'s grasped_object_name mechanism),
# so its own voxels aren't treated as an obstacle by the planner (reset_base_to_start()'s planned move; the per-episode
# reset has no planned move any more).
# Value is place_small_config.py::PlaceResetConfig's source of truth.
GRASPED_OBJECT_NAME = place_config.RESET_DEFAULT.grasped_object_name

# Demonstration file (under task_assets_path/demonstrations_yan) for the
# "demonstration" phase below -- see MmtOnlineRlEnv.reset_base_arm()'s
# arm_move_phases mechanism. Value is
# place_small_config.py::PlaceResetConfig's source of truth.
DEMONSTRATION_NAME = place_config.RESET_DEFAULT.demonstration_name

# Per-episode arm-only reset sequence -- see MmtOnlineRlEnv.reset_base_arm()'s
# arm_move_phases mechanism (mmt_zebase's PtrTaskOnlineRl task). Two variants,
# selected by _arm_move_phases_for_reset() based on whether THIS reset
# requests mobile-base calibration (see PlaceResetConfig.calibrate_every_episode;
# the reset never forces one, see PlaceSmallEnv._require_valid_calibration).
# 2026-12-01: NEITHER variant has a "planned" return-to-posture move any more -- the arm goes from the back-off
# straight to the demonstration re-approach; the calibrating variant only adds the calibration (head sweep, look at
# the jig, pose estimate) in front of that move, with the arm where the back-off left it.
#
# CALIBRATING_ARM_MOVE_PHASES -- used only if calibrate_every_episode is True:
#   1. "manual_relative" -- back off from contact along the insertion axis, a
#      compliant +5cm lift (chassis Z), via mmt_zebase's own
#      HybridCartesianController. Replaces the old client-side
#      _reset_phase1() heuristic lift -- see that method's docstring.
#   2. "demonstration" -- re-approach the jig along DEMONSTRATION_NAME's
#      recorded place_target pose, with perform_mobile_base_calibration set --
#      the only step that deliberately re-establishes contact, which a
#      collision-free planner cannot be asked to do.
CALIBRATING_ARM_MOVE_PHASES = (
    ArmMovePhase(type="manual_relative", axis="z", positive_direction=True,
                distance_meters=0.05),
    ArmMovePhase(type="demonstration"),
)

# RESET_ARM_MOVE_PHASES -- the STEADY-STATE, non-calibrating per-episode
# sequence (every reset once a calibration has already been confirmed this
# run): back off, then re-approach directly via the demonstration -- no
# "planned" return-to-posture phase (it is not used in the calibrating variant
# either since 2026-12-01), and calibration isn't requested here.
RESET_ARM_MOVE_PHASES = (
    ArmMovePhase(type="manual_relative", axis="z", positive_direction=True,
                distance_meters=0.05),
    ArmMovePhase(type="demonstration"),
)


def _arm_move_phases_for_reset(
        perform_mobile_base_calibration: bool,
        target_bias: tuple[float, ...] = (0.0,) * 6,
) -> tuple[ArmMovePhase, ...]:
    """CALIBRATING_ARM_MOVE_PHASES (with perform_mobile_base_calibration set
    on its "demonstration" phase) when THIS reset requests calibration, else
    the same two phases without the calibration flag (RESET_ARM_MOVE_PHASES; neither has a
    "planned" move) -- see PlaceResetConfig.calibrate_every_episode and
    _reset_robot() for when each applies. target_bias
    (see PlaceSmallEnv._sample_target_bias()) is set on the "demonstration" phase
    of whichever sequence is selected -- the default, all zeros, leaves that
    phase at ArmMovePhase's own no-bias default. Returns a fresh tuple (via
    dataclasses.replace) rather than mutating CALIBRATING_ARM_MOVE_PHASES/
    RESET_ARM_MOVE_PHASES' own ArmMovePhase instances in place, since those
    are shared module-level state reused by every call."""
    base_phases = (CALIBRATING_ARM_MOVE_PHASES if perform_mobile_base_calibration
                   else RESET_ARM_MOVE_PHASES)
    return tuple(
        dataclasses.replace(
            phase,
            perform_mobile_base_calibration=perform_mobile_base_calibration,
            target_bias=target_bias)
        if phase.type == "demonstration" else phase
        for phase in base_phases)

# Read from place_config so this stays in sync with offline tools (e.g.
# generate_reward_replay_video.py) that simulate the training loop's
# episode/reset segmentation over a recorded demo -- see
# PlaceResetConfig.episode_reset_wait_seconds/_with_calibration's docstrings
# in config/place_config.py for the full rationale/tuning notes.
EPISODE_RESET_WAIT_SECONDS = place_config.RESET_DEFAULT.episode_reset_wait_seconds
EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION = (
    place_config.RESET_DEFAULT.episode_reset_wait_seconds_with_calibration)

# Per-(windowed)-tick feature layout (see _windowed_tick_features): twist + a
# raw wrench window. FT_STEPS/FT_DIM mirror MmtEnvConfig's ft_steps/ft_dim
# defaults (unmodified below) AND contact_state_tcn.py's
# WRENCH_SAMPLES_PER_STEP/N_WRENCH_AXES -- imported from there (not
# hardcoded) so the two can never silently drift out of sync, since
# PlaceStateEncoder below warm-starts from that module's pretrained
# checkpoint. PUBLIC (not underscore-prefixed): a real interface -- this
# module's own PlaceStateEncoder needs these exact numbers to split the flat
# state back into its sub-components.
FT_STEPS = WRENCH_SAMPLES_PER_STEP
FT_DIM = N_WRENCH_AXES
TWIST_FEAT_DIM = TWIST_DIM
WRENCH_FEAT_DIM = FT_STEPS * FT_DIM
WINDOWED_TICK_DIM = TWIST_FEAT_DIM + WRENCH_FEAT_DIM

# Current (unwindowed) pose feature dim, appended ONCE per assemble_state call
# (not stacked across the window, unlike twist/wrench): the current reading
# alone already determines position/orientation, no history needed there --
# unlike the wrench/twist trajectory, whose within-window SHAPE is exactly
# what contact_latent needs to summarize (controller filter state, actual
# contact geometry -- see module docstring).
#
# Dimensionality matches what each action mode actually CONTROLS, not a fixed
# 7 -- see assemble_state's docstring:
#   3D: position(x,y) + yaw as [sin,cos] = 2+2 = 4 (no z: 3D's Z is fixed, not
#       learned; no roll/pitch: those are environment-owned tilt hold).
#   4D: position(x,y,z) + yaw as [sin,cos] = 3+2 = 5.
#   6D: position(x,y,z) + sign-continuous quaternion(4) = 3+4 = 7 (full
#       orientation, since 6D's policy owns the complete twist).
# [sin,cos] rather than a raw yaw scalar for 3D/4D: a bare scalar reintroduces
# the exact +/-180deg wrap-around discontinuity _sign_continuous_quat's
# quaternion exists to avoid for the full-orientation case.
_POSE_FEAT_DIMS = {"3D": 4, "4D": 5, "6D": 7}

# Per-axis contact force/torque safety limit (N / N*m) -- PLACEHOLDER values, copied
# from the pick task, not yet derived from the ATI transducer's actual rated range or
# retuned for place's contact profile. Componentwise (|Fx|,|Fy|,|Fz| and
# |Tx|,|Ty|,|Tz| each independently), NOT a combined norm: trips on a large reading
# on a single axis even if the others are small. See
# PlaceSmallEnv._exceeds_force_torque_limits().
MAX_FORCE_N = 30.0
MAX_TORQUE_NM = 15.0


def _roll_pitch_hold_velocity(env) -> np.ndarray:
    """Return a chassis-frame angular velocity that restores reference tilt.

    Holding roll/pitch while leaving yaw free is represented geometrically as
    aligning the CURRENT tool +Z axis with its construction-time direction.
    That constrains exactly two rotational DoFs and is invariant to rotation
    around the tool axis. Complete RPY readings are converted to rotations
    before extracting those axes; individual Euler components are never mixed,
    so a sensor representation jump between +pi and -pi cannot create a false
    orientation error.

    The shortest axis-angle rotation mapping current_axis -> reference_axis is
    a valid chassis-frame angular-velocity direction. Its magnitude is scaled
    by ``cfg.orientation_hold_gain`` and bounded by
    ``cfg.max_orientation_hold_rate``. The policy's chassis-+Z yaw velocity is
    added separately in :func:`denormalize_action`.

    Learner-side/fake environments have no robot status. Returning zero there
    keeps action-shape tests and agent construction independent of hardware.
    """
    if env._status is None:
        return np.zeros(3, np.float32)

    from scipy.spatial.transform import Rotation

    current_rpy = np.asarray(env.current_ee_pose()[3:6], np.float64)
    reset_rpy = np.asarray(env.reset_ee_orientation, np.float64)[:3]
    if not np.all(np.isfinite(current_rpy)) or not np.all(np.isfinite(reset_rpy)):
        return np.zeros(3, np.float32)

    tool_z = np.array([0.0, 0.0, 1.0], np.float64)
    current_axis = Rotation.from_euler("xyz", current_rpy).apply(tool_z)
    reference_axis = Rotation.from_euler("xyz", reset_rpy).apply(tool_z)

    cross = np.cross(current_axis, reference_axis)
    sin_angle = float(np.linalg.norm(cross))
    cos_angle = float(np.clip(np.dot(current_axis, reference_axis), -1.0, 1.0))
    if sin_angle < 1e-8:
        if cos_angle > 0.0:
            tilt_error = np.zeros(3, np.float64)
        else:
            # Exactly opposite axes have infinitely many shortest corrections.
            # Choose a stable chassis axis perpendicular to current_axis. This
            # should be unreachable under PlaceSmallEnv's much tighter orientation
            # safety bound, but keeps the controller defined for all inputs.
            basis = np.eye(3)[int(np.argmin(np.abs(current_axis)))]
            axis = np.cross(current_axis, basis)
            axis /= np.linalg.norm(axis)
            tilt_error = np.pi * axis
    else:
        angle = np.arctan2(sin_angle, cos_angle)
        tilt_error = cross * (angle / sin_angle)

    correction = env.cfg.orientation_hold_gain * tilt_error

    magnitude = float(np.linalg.norm(correction))
    max_rate = float(env.cfg.max_orientation_hold_rate)
    if magnitude > max_rate and magnitude > 0.0:
        correction *= max_rate / magnitude
    return correction.astype(np.float32)


def denormalize_action(env, action) -> np.ndarray:
    """Map the configured normalized policy action to a physical TCP twist.

    ``3D``: ``[x, y, yaw]`` -> X/Y + fixed downward Z + tilt hold + chassis-Z yaw.
    ``4D``: ``[x, y, z, yaw]`` -> learned XYZ + tilt hold + chassis-Z yaw.
    ``6D``: ``[x, y, z, wx, wy, wz]`` -> original unrestricted full twist.

    The result goes through velocity-mode compliant control. Safety checks in
    :meth:`PlaceSmallEnv.step` may replace the entire result with zero.
    """
    mode = env.action_config.mode
    action_dim = _ACTION_DIMS[mode]
    a = np.asarray(action, np.float32).reshape(-1)
    if a.shape != (action_dim,):
        raise ValueError(
            f"Place {mode} policy action must have shape ({action_dim},), got {a.shape}")
    learned = np.clip(a, -1.0, 1.0) * _ACTION_SCALES[mode]

    if mode == "6D":
        return learned.astype(np.float32)

    if mode == "3D":
        linear_velocity = np.array(
            [learned[0], learned[1], env.action_config.fixed_downward_speed],
            np.float32,
        )
        yaw_rate = learned[2]
    else:  # 4D
        linear_velocity = learned[:3]
        yaw_rate = learned[3]

    angular_velocity = _roll_pitch_hold_velocity(env)
    angular_velocity[2] += yaw_rate   # policy yaw is explicitly about chassis +Z
    return np.concatenate([linear_velocity, angular_velocity]).astype(np.float32)


def normalize_action(env, status):
    """Project a SERVER-SIDE intervention onto the configured policy action.

    Recover the human's full 6-DoF twist from the ZZK server's executed-action
    feedback, retain the components owned by the selected 3D/4D/6D mode, and
    map them back to [-1,1]. In 3D, fixed Z + tilt hold are environment-owned;
    in 4D, only tilt hold is environment-owned; in 6D, all components survive.

    For an intervention transition to be exactly attributable to its stored
    action, teleoperation must remain on the selected mode's manifold. Any
    out-of-manifold components are projected away and cannot be reconstructed
    from the stored action.

    Reads status["executed_parts_reference_motions"] — a ring buffer, oldest first, of
    samples each tagged with a "source" (TELEOP_SOURCE for teleop) and, per part, an
    applied "chassis_V_tcp" twist when velocity_command_valid (see
    zzk_api_client.py::_extract_executed_parts_reference_motions). Averages
    chassis_V_tcp over the teleop-sourced samples for this arm since the last
    observation — mirrors the F/T buffer-mean pattern in ft_feature(mode="mean").
    Returns None if no teleop-sourced sample with a valid velocity command is present
    (no intervention this step).
    """
    part = f"{env.arm}_arm"
    motions = status.get("executed_parts_reference_motions") or []
    velocities = []
    for sample in motions:
        if sample.get("source") != TELEOP_SOURCE:
            continue
        arm_motion = sample.get("part_motions", {}).get(part)
        v = None if arm_motion is None else arm_motion.get("chassis_V_tcp")
        if v is not None:
            velocities.append(np.asarray(v, np.float32)[:6])   # full twist
    if not velocities:
        return None
    v_mean = np.mean(velocities, axis=0)
    mode = env.action_config.mode
    policy_velocity = v_mean[_INTERVENTION_COMPONENTS[mode]]
    return np.clip(
        policy_velocity / _ACTION_SCALES[mode], -1.0, 1.0).astype(np.float32)


def bang_bang_attractor_action(env) -> np.ndarray:
    """Constant-speed ("bang-bang", NOT proportional) base/attractor policy
    for residual RL -- see place_config.py::PlaceResidualConfig for the
    tunable speeds and the full rationale, and
    envs/mmt_online_rl_env.py::ResidualActionWrapper, which adds this
    function's output to the residual SAC policy's own action every step
    (training/mmt_online_rl_residual.py is the entry point that wires the
    two together). "4D" mode only ([vx, vy, vz, yaw_rate]) -- raises if
    ``env``'s configured mode is anything else.

    Direction is toward the jig/EEF-target frame's origin (x, y, z) and zero
    yaw, at a FIXED speed per axis (no proportional term) -- computed in
    JIG-FRAME terms, then ROTATED into chassis frame (via the SAME live
    eef_target_T_chassis rotation current_ee_pose_eef_target_frame() uses
    internally) before being returned, since the jig frame is rotated
    (~95 deg yaw, ~177 deg roll for this mount -- see
    DEMONSTRATED_CHASSIS_T_EEF_TARGET) relative to chassis frame: a
    jig-frame direction is NOT a valid chassis-frame action as-is, UNLIKE
    PlaceActionConfig.fixed_downward_speed (3D mode's constant descent),
    which is written directly in chassis frame and needs no such rotation.
    Confirmed empirically before this rotation step was added: starting 5cm
    above the target, the un-rotated version commanded chassis v_z=+0.01 m/s
    (UP) instead of -0.01 m/s (down) -- exactly the "goes upward" behavior
    this fixes.

    Rotating mixes the per-axis speeds across chassis x/y/z (unavoidable --
    rotation preserves the total speed, not each axis's own component,
    since jig axes don't line up with chassis axes here); yaw is only
    approximate, since the 4D action can only command chassis-Z angular
    velocity (roll/pitch are the environment's own tilt-hold) -- the jig-Z
    axis is only ~5.7 deg off from anti-parallel to chassis-Z for this
    mount, so the discarded x/y angular components are small.

    Returns all-zero (no attraction) when no valid mobile-base calibration
    is available yet -- same "safe no-op fallback" convention as
    current_ee_pose_eef_target_frame()'s own docstring.

    Sequential reach (PlaceResidualConfig.xy_first, on by default): reach x and y first, then z -- the z
    command stays 0 until |x| and |y| (jig frame) are within xy_reach_tolerance."""
    if env.action_config.mode != "4D":
        raise ValueError(
            f"bang_bang_attractor_action only supports PlaceActionConfig.mode="
            f"'4D' ([vx,vy,vz,yaw_rate]), got {env.action_config.mode!r}.")
    if env._status is None:
        return np.zeros(4, np.float32)
    eef_target_T_chassis = _eef_target_T_chassis(env._status)
    if eef_target_T_chassis is None:
        return np.zeros(4, np.float32)
    pose = _compose_rpy_poses(eef_target_T_chassis, env.current_ee_pose())
    x, y, z, _roll, _pitch, yaw = pose

    from scipy.spatial.transform import Rotation

    cfg = place_config.RESIDUAL_DEFAULT
    # xy_first (PlaceResidualConfig, default True): hold z until x and y are within xy_reach_tolerance (jig frame), then descend.
    z_speed = cfg.z_speed
    if cfg.xy_first and (abs(x) > cfg.xy_reach_tolerance or abs(y) > cfg.xy_reach_tolerance):
        z_speed = 0.0
    jig_linear = np.array([-np.sign(x) * cfg.xy_speed, -np.sign(y) * cfg.xy_speed,
                           -np.sign(z) * z_speed])
    jig_angular = np.array([0.0, 0.0, -np.sign(yaw) * cfg.yaw_speed])
    chassis_T_eef_target = Rotation.from_euler("xyz", eef_target_T_chassis[3:6]).inv()
    chassis_linear = chassis_T_eef_target.apply(jig_linear)
    chassis_angular = chassis_T_eef_target.apply(jig_angular)

    return np.array([
        chassis_linear[0] / MAX_SPEED,
        chassis_linear[1] / MAX_SPEED,
        chassis_linear[2] / MAX_SPEED,
        chassis_angular[2] / MAX_ANGULAR_SPEED,
    ], np.float32)


def _sign_continuous_quat(env, pose: np.ndarray) -> np.ndarray:
    """``[qx,qy,qz,qw]`` from ``pose``'s ``[rx,ry,rz]``, in place of ZZK's raw
    fixed-RPY.

    ZZK's ``[rx,ry,rz]`` (see ``zzk_api_ctypes_client.cc``'s ``ToFixedRpy``
    calls) is singular at pitch=+/-90deg and discontinuous at +/-180deg on
    roll/yaw -- confirmed empirically on the real robot's actual place-task
    pose (roll sits at ~179deg, right at that boundary). A quaternion removes
    both failure modes, except for its own +/-q sign ambiguity: since this is
    an ABSOLUTE orientation (not a near-identity error with an obvious
    canonical sign like ``qw>=0``), that's resolved by continuity against the
    PREVIOUS tick's quaternion instead (``env._prev_quat``, reset to ``None``
    each episode in :meth:`PlaceSmallEnv.reset`) -- so consecutive ticks in the
    observation window never see a spurious sign flip.
    """
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_euler("xyz", pose[3:6]).as_quat().astype(np.float32)
    if env._prev_quat is not None and np.dot(quat, env._prev_quat) < 0:
        quat = -quat
    env._prev_quat = quat
    return quat


def _yaw_sin_cos(pose: np.ndarray) -> np.ndarray:
    """``[sin(yaw), cos(yaw)]`` from ``pose``'s ``rz`` (fixed-RPY yaw -- the
    third, extrinsic-Z component of the ``xyz`` Euler decomposition used
    throughout this codebase) -- the 3D/4D action modes' single controlled
    rotational DoF (policy yaw is explicitly about chassis +Z, see
    denormalize_action). Unlike _sign_continuous_quat's quaternion, no
    continuity tracking is needed: sin/cos of an angle has no sign-flip
    ambiguity to begin with, so this is safe to call independently every tick.

    ``pose`` is expected already composed into EEF-TARGET frame (see
    assemble_state) for consistency with the position components alongside
    it, and because chassis-heading docking error would otherwise leak back
    into "yaw" the same way it would into position -- this assumes the
    EEF-TARGET frame's Z axis is aligned with chassis Z (true for a
    roughly-level, top-down insertion approach, which is what
    DEMONSTRATED_CHASSIS_T_EEF_TARGET was captured from); revisit if that
    assumption is ever violated."""
    yaw = float(pose[5])
    return np.array([np.sin(yaw), np.cos(yaw)], np.float32)


def _eef_target_T_chassis(status: dict) -> np.ndarray | None:
    """The EEF-TARGET frame's pose in the current chassis frame -- replaces
    jig_target_T_chassis (still read from status elsewhere, kept, not removed)
    as the reference assemble_state()/_within_state_range()/
    _maybe_publish_pose_action_frame() compose the live gripper-tip pose
    against, per DEMONSTRATED_CHASSIS_T_EEF_TARGET's docstring on why.

        eef_target_T_chassis
            = inverse(DEMONSTRATED_CHASSIS_T_EEF_TARGET) * inverse(Δ)

    where Δ = chassis_T_demonstrated_chassis (current_chassis_T_demonstrated_
    chassis) is the SAME live mobile-base-calibration correction the
    demonstration-move reset target itself uses -- see ptr_task_online_rl.cc's
    corrected_chassis_T_arm_tip = Δ * demonstrated_chassis_T_arm_tip. Returns
    None when mobile_base_calibration_valid is false -- callers must treat
    that as "not available", never fall back to identity silently (same
    validity requirement Δ has always had elsewhere in this file)."""
    if not status.get("mobile_base_calibration_valid", False):
        return None
    delta = np.asarray(
        status.get("chassis_T_demonstrated_chassis", np.zeros(6, np.float64)), np.float64)
    demonstrated_chassis_T_current_chassis = _invert_rpy_pose(delta)
    eef_target_T_demonstrated_chassis = _invert_rpy_pose(DEMONSTRATED_CHASSIS_T_EEF_TARGET)
    return _compose_rpy_poses(
        eef_target_T_demonstrated_chassis, demonstrated_chassis_T_current_chassis)


class PlaceDistanceShapedReward(SuccessReward):
    """Wraps another SuccessReward (PlaceSuccessClassifier today) and blends
    its dense reward with a geometric position+yaw shaping term computed
    directly from the jig/EEF-target-frame gripper-tip pose -- so the agent
    gets a smooth, informative gradient toward the target well before the
    wrapped reward's own contact/wrench-based signal has anything to say
    (far from the object, a StatefulGRU classifier's P(success) is close to
    flat/uninformative). See PlaceRewardConfig.use_distance_shaping/
    distance_reward_weight/distance_include_z for the tunable knobs.

        reward(obs, action) = (1 - weight) * inner.reward(obs, action)
                               + weight * distance_reward(obs)

    Both terms are bounded in [0, 1], so the combined reward is too,
    regardless of ``weight`` -- the overall reward SCALE this run's SAC
    hyperparameters (discount, etc.) were tuned against is unchanged.
    ``weight=0`` reproduces ``inner``'s own reward() exactly.

    ``is_success()``/``success_probability()`` DELEGATE VERBATIM to
    ``inner`` -- episode termination is governed ONLY by the wrapped
    classifier's own sustained-success criterion, completely independent of
    ``weight``. Deliberate: however imperfect the geometric shaping term is
    (the true successful-insertion region is offset ~2cm in x/y from the
    assumed jig origin this term measures against -- see
    PlaceResidualConfig's own docstring), it must never be able to change
    what counts as success, only how quickly training gets there.

    ``distance_reward(obs)`` reuses the SAME two tolerance constants
    (STATE_RANGE/ORIENTATION_RANGE) already used for place's own safety
    logic (``_within_state_range``) as the normalization scale, rather than
    introducing a third, redundant tuning constant::

        d_pos = ||[x, y, z (if include_z)]|| / STATE_RANGE
        d_yaw = |yaw| / ORIENTATION_RANGE
        d     = sqrt(d_pos**2 + d_yaw**2)
        distance_reward = 1 - clip(d, 0, 1)   # 1 at the target, 0 at/beyond
                                               # the tolerance-box edge

    Returns ``inner``'s own reward unmodified (``weight`` has no effect) if
    the jig-frame pose isn't available yet (mobile-base calibration not
    valid, or no status yet) -- same fail-safe convention as
    ``_within_state_range()``'s own calibration gate."""

    def __init__(self, inner: SuccessReward, *, arm: str, weight: float,
                include_z: bool = True):
        self.inner = inner
        self.arm = arm
        self.weight = weight
        self.include_z = include_z

    def reset(self, obs: dict | None = None) -> None:
        self.inner.reset(obs)

    def success_probability(self, obs: dict, action: dict | None = None) -> float:
        return self.inner.success_probability(obs, action)

    def is_success(self, obs: dict, action: dict | None = None) -> bool:
        return self.inner.is_success(obs, action)   # termination: classifier-only, see class docstring

    def reward(self, obs: dict, action: dict | None = None) -> float:
        r_success = self.inner.reward(obs, action)
        r_dist = self._distance_reward(obs)
        if r_dist is None:
            return r_success
        return (1.0 - self.weight) * r_success + self.weight * r_dist

    def _distance_reward(self, status: dict) -> float | None:
        eef_target_T_chassis = _eef_target_T_chassis(status)
        if eef_target_T_chassis is None:
            return None
        state = status.get("state")
        if state is None or getattr(state, "size", 0) == 0:
            return None
        state = np.asarray(state, dtype=np.float32)
        if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
            return None
        chassis_T_gripper_tip = state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)[
            STATE_POSE_ROWS[f"chassis_T_{self.arm}_gripper_tip"]]
        x, y, z, _roll, _pitch, yaw = _compose_rpy_poses(
            eef_target_T_chassis, chassis_T_gripper_tip)
        pos_sq = x ** 2 + y ** 2 + (z ** 2 if self.include_z else 0.0)
        d_pos = np.sqrt(pos_sq) / STATE_RANGE
        d_yaw = abs(float(yaw)) / ORIENTATION_RANGE
        d = np.sqrt(d_pos ** 2 + d_yaw ** 2)
        return float(1.0 - min(d, 1.0))


def _wrench_window_feature(env) -> np.ndarray:
    """Raw per-tick wrench window ``(ft_steps, ft_dim)``, gripper-tip frame,
    flattened -- zeros if the buffer or the sensor pose isn't available this
    tick (e.g. the mmt_zebase F/T-sensor-pose exposure isn't built/deployed --
    same fallback as ``PlaceSuccessClassifier.gripper_tip_wrench_buffer``).

    Deliberately RAW, not summarized/compressed: this module's own
    ``PlaceStateEncoder`` (a Flax port of
    rewards/place/contact_state_tcn.py's ContactStateTCN, warm-started from
    its pretrained checkpoint) is the first layer of the SAC agent's own
    network, so its weights get gradients from the RL loss. This env only
    hands over the raw window.

    Reads ``env._status`` (the RAW ``receive_status()`` dict) directly, same
    as the reward -- the structured view doesn't expose
    ``gripper_tip_T_{arm}_arm_force_sensor``.

    Uses the module-level FT_STEPS/FT_DIM (not env.cfg.ft_steps/ft_dim) so this
    can never silently drift out of sync with WINDOWED_TICK_DIM/state_dim's
    own derivation from those same constants.
    """
    n, d = FT_STEPS, FT_DIM
    status = env._status or {}
    buf = status.get(f"{env.arm}_arm_wrench_buffer")
    sensor_pose = status.get(f"gripper_tip_T_{env.arm}_arm_force_sensor")
    out = np.zeros((n, d), np.float32)
    if buf is not None and sensor_pose is not None:
        buf = np.asarray(buf, np.float32)
        if buf.size > 0:
            win = wrench_sensor_to_gripper_tip(buf, sensor_pose)[:, :d]
            k = min(n, win.shape[0])
            out[-k:] = win[-k:]
    return out.reshape(-1)


def _windowed_tick_features(env, structured) -> np.ndarray:
    """One control tick's [twist, wrench] features, concatenated -- the part
    that gets STACKED across OBS_WINDOW_LEN ticks in assemble_state (pose is
    computed separately there and appended once, unwindowed -- see that
    function's docstring for why):
      twist (6)    -- measured EE twist, gripper-tip frame (env.twist_feature).
      wrench (240) -- RAW gripper-tip-frame wrench window, see
                      _wrench_window_feature.
    """
    twist_feat = env.twist_feature(structured)
    wrench_feat = _wrench_window_feature(env)
    return np.concatenate([twist_feat, wrench_feat]).astype(np.float32)


SEAT_CALIBRATION_MAX_OFFSET = 0.05   # m: a seated position farther than this from the configured target (the state box half-width) is refused as a mistake


def seat_calibration(delta: np.ndarray, current_chassis_T_tip: np.ndarray, target_cfg: np.ndarray) -> dict:
    """Seat calibration math (the same as place_middle_cam / place_large_cam; all full SE(3), see _compose_rpy_poses).

        s_meas = inverse(Δ) * chassis_T_tip      the seated tip pose in the Δ-corrected demonstrated-chassis frame
        e      = s_meas[:3] - target_cfg[:3]     error of the configured seat position (Δ error + grasp change)
        bias   = R(Δ) e                          the same offset as a CHASSIS-frame vector

    The reset hovers at Δ * (demonstrated pose) + bias_translation (the bias is pre-multiplied, chassis frame), so adding ``bias`` to the bias center moves the hover by exactly ``e`` in the demonstrated-chassis
    frame. The EEF target position becomes s_meas[:3], so the pose the policy sees is relative to the physical seat. The orientation of the target is NOT changed (only reported).
    Returns dict(seated=s_meas, offset=e, chassis_bias=bias, new_target=target with the seated xyz, rotation_diff_deg=roll, pitch, yaw of target_cfg^-1 * s_meas)."""
    delta = np.asarray(delta, np.float64)
    target_cfg = np.asarray(target_cfg, np.float64)
    seated = _compose_rpy_poses(_invert_rpy_pose(delta), np.asarray(current_chassis_T_tip, np.float64)).astype(np.float64)
    offset = seated[:3] - target_cfg[:3]
    shifted = _compose_rpy_poses(delta, np.concatenate([offset, np.zeros(3)])).astype(np.float64)
    chassis_bias = shifted[:3] - delta[:3]
    new_target = target_cfg.copy()
    new_target[:3] = seated[:3]
    rot = _compose_rpy_poses(_invert_rpy_pose(target_cfg), seated)[3:6].astype(np.float64)
    return dict(seated=seated, offset=offset, chassis_bias=chassis_bias, new_target=new_target, rotation_diff_deg=np.degrees(rot))


def relative_to_start(env, pose) -> np.ndarray:
    """``pose`` ([x, y, z, rx, ry, rz], target frame) minus the episode's start pose ``env._start_target_pose`` (set from the first pose after reset(), so the first tick is exactly zero); the angles
    are wrapped to [-pi, pi]. A constant error of the target-frame estimate cancels. Returns a new 6-vector."""
    pose = np.asarray(pose, np.float64)
    if env._start_target_pose is None:
        env._start_target_pose = pose.copy()
    rel = pose - env._start_target_pose
    rel[3:] = (rel[3:] + np.pi) % (2.0 * np.pi) - np.pi
    return rel


def assemble_state(env, structured) -> np.ndarray:
    """Placing state = a fixed OBS_WINDOW_LEN-tick window of [twist, wrench]
    features (see _windowed_tick_features), oldest-first, flattened, PLUS the
    CURRENT (unwindowed) gripper-tip pose appended once -- see module
    docstring for why pose needs no history while [twist, wrench] does.

    The pose is expressed in the EEF-TARGET frame (eef_target_T_gripper_tip =
    eef_target_T_chassis * chassis_T_gripper_tip, see _eef_target_T_chassis()
    and DEMONSTRATED_CHASSIS_T_EEF_TARGET's docstring), not the raw chassis
    frame and not the annotation-based jig_target_T_chassis (kept, still read
    from status elsewhere, but no longer used here -- real-world testing found
    manually placing the jig_target_name map annotation wasn't accurate enough
    for a usable success target). This makes the observation invariant to
    base-docking error across resets/runs, given a valid calibration;
    PlaceSmallEnv._reset_robot() guarantees mobile_base_calibration_valid before an
    episode is ever allowed to start, so this does not re-check it here.
    eef_target_T_chassis defaults to identity (effectively falling back to raw
    chassis frame) only in fake_env mode, where env._status is None and no
    real calibration ever ran -- observation shape must still be well-defined
    there for agent/buffer construction.

    The pose feature's CONTENT (not just its dimensionality, see
    _POSE_FEAT_DIMS) matches what the configured action mode actually
    controls -- 3D/4D expose only the single yaw DoF they act on (as
    [sin,cos], via _yaw_sin_cos), not the full orientation 6D's policy needs:
      3D: [x, y, sin(yaw), cos(yaw)]              (4) -- no z, no roll/pitch.
      4D: [x, y, z, sin(yaw), cos(yaw)]            (5) -- no roll/pitch.
      6D: [x, y, z, qx, qy, qz, qw]                (7) -- full orientation,
          via _sign_continuous_quat (needs env._prev_quat continuity
          tracking; _yaw_sin_cos needs none, see its own docstring).

    ``env._obs_window`` (a ``deque(maxlen=OBS_WINDOW_LEN)``) is cleared each
    episode in :meth:`PlaceSmallEnv.reset`; the FIRST tick after that pads the
    window by repeating itself ``OBS_WINDOW_LEN`` times (matching hil-serl's
    ``ChunkingWrapper`` convention), since there's no real history yet.
    """
    feat = _windowed_tick_features(env, structured)
    if len(env._obs_window) == 0:
        env._obs_window.extend([feat] * env._obs_window.maxlen)
    else:
        env._obs_window.append(feat)
    windowed = np.concatenate(list(env._obs_window)).astype(np.float32)

    chassis_T_gripper_tip = env.pose_feature(structured)   # [x,y,z,rx,ry,rz]
    eef_target_T_chassis = _eef_target_T_chassis(env._status or {})
    if eef_target_T_chassis is None:   # fake_env only -- see docstring above
        eef_target_T_chassis = np.zeros(6, np.float64)
    pose = _compose_rpy_poses(eef_target_T_chassis, chassis_T_gripper_tip)

    mode = env.action_config.mode
    if place_config.POSE_RELATIVE_TO_START:
        pose = relative_to_start(env, pose)
    if mode == "6D":
        pose_feat = np.concatenate([pose[:3], _sign_continuous_quat(env, pose)])
    elif mode == "4D":
        pose_feat = np.concatenate([pose[:3], _yaw_sin_cos(pose)])
    else:  # "3D"
        pose_feat = np.concatenate([pose[:2], _yaw_sin_cos(pose)])
    blocks = [windowed, pose_feat]
    if place_config.VELOCITY_FEATURE:
        # Measured tip velocity in the same (target) frame as the pose -- see target_frame_velocity. The previous pose is cleared each episode in PlaceSmallEnv.reset().
        blocks.append(target_frame_velocity(pose, env._prev_target_pose, env.control_period, mode))
        env._prev_target_pose = np.asarray(pose, np.float64).copy()
    return np.concatenate(blocks).astype(np.float32)


class WrenchEncoder(nn.Module):
    """Flax reimplementation of rewards/place/classifier_common.py's
    WrenchEncoder (the shared PyTorch class both StatefulGRU and
    ContactStateTCN use) -- LayerNorm in place of BatchNorm throughout (see
    that class's ``norm`` arg / ``ChannelLayerNorm`` docstring for why:
    BatchNorm's running statistics don't play well with SAC's batch-size-1
    acting vs. batch-size-256 training, or its target-network/EMA-updated
    params -- contact_state_tcn.py's pretraining already uses ``norm="layer"``
    for exactly this reason, so this port's weights transfer exactly, not
    approximately).

    Compresses one tick's ``(FT_STEPS, FT_DIM)`` raw wrench window into a
    compact embedding via a causal Conv1d stack. Flax's ``nn.Conv``/``nn.Dense``
    broadcast over ANY number of leading batch dims automatically (unlike
    PyTorch, which needed an explicit ``(B, T, N, A) -> (B*T, N, A)`` reshape
    in the original) -- so this runs directly on the
    ``(B', OBS_WINDOW_LEN, FT_STEPS, FT_DIM)`` tensor ContactStateEncoder
    passes in, no manual batch/window merging needed.
    """
    hidden_channels: tuple[int, ...] = tuple(WRENCH_HIDDEN_CHANNELS)
    embed_dim: int = WRENCH_EMBED_DIM
    kernel_size: int = WRENCH_KERNEL_SIZE

    @nn.compact
    def __call__(self, wrench):
        """``wrench``: ``(..., FT_STEPS, FT_DIM)``. Returns ``(..., embed_dim)``."""
        x = wrench
        for ch in self.hidden_channels:
            x = nn.Conv(features=ch, kernel_size=(self.kernel_size,), padding="SAME")(x)
            x = nn.LayerNorm()(x)
            x = nn.relu(x)
        x = x[..., -1, :]   # causal ("last") pool over time -- matches WRENCH_POOL="last"
        return nn.Dense(self.embed_dim)(x)


class _FlaxCausalTemporalBlock(nn.Module):
    """Flax port of rewards/place/contact_state_tcn.py's TemporalBlock -- two
    LEFT-padded (causal) dilated Conv1d layers + LayerNorm + ReLU, with a
    residual connection (1x1 conv projection if the channel count changes).
    Flax convs are channels-LAST, so causal left-padding is just an
    asymmetric ``padding=[(pad, 0)]`` -- no transpose dance needed here,
    unlike the PyTorch side's ``ChannelLayerNorm`` (channels-first there).
    No dropout: that's pretraining-only regularization with no principled
    carry-over into RL fine-tuning (matches this file's WrenchEncoder, which
    never had dropout either)."""
    out_channels: int
    kernel_size: int
    dilation: int

    @nn.compact
    def __call__(self, x):
        """x: (..., T, C_in) -> (..., T, out_channels)."""
        residual = x
        pad = (self.kernel_size - 1) * self.dilation

        h = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size,),
                    kernel_dilation=(self.dilation,), padding=[(pad, 0)])(x)
        h = nn.relu(nn.LayerNorm()(h))
        h = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size,),
                    kernel_dilation=(self.dilation,), padding=[(pad, 0)])(h)
        h = nn.relu(nn.LayerNorm()(h))

        if residual.shape[-1] != self.out_channels:
            residual = nn.Conv(features=self.out_channels, kernel_size=(1,))(residual)
        return nn.relu(h + residual)


class ContactStateEncoder(nn.Module):
    """Flax port of rewards/place/contact_state_tcn.py's ContactStateTCN
    EMBEDDING path (WrenchEncoder + causal TemporalBlock stack + final
    projection) -- NOT its classifier_head, which is pretraining-only and has
    no role in RL (the policy/critic only ever need contact_latent).
    Optionally warm-started from that module's pretrained ``model_final.pt``
    checkpoint (see warm_start_encoder_params) and optionally frozen (see
    ``frozen`` below) -- both independently selectable, since neither implies
    the other (e.g. a frozen random-init encoder is a valid, if unusual,
    ablation)."""
    num_channels: tuple[int, ...]
    kernel_size: int
    dilation_base: int
    contact_embed_dim: int = place_config.ENCODER_DEFAULT.embed_dim
    frozen: bool = False

    @nn.compact
    def __call__(self, windowed):
        """windowed: ``(*batch_shape, OBS_WINDOW_LEN, WINDOWED_TICK_DIM)`` ->
        ``(*batch_shape, contact_embed_dim)``. Flattens any batch-shape prefix
        to a single leading dim before calling WrenchEncoder/TemporalBlock
        (always >=1, so no ndim-dependent branching needed), then restores it
        on the way out."""
        *batch_shape, k, _ = windowed.shape
        flat = windowed.reshape(-1, k, windowed.shape[-1])   # (B', K, WINDOWED_TICK_DIM)

        twist = flat[..., :TWIST_FEAT_DIM]
        wrench = flat[..., TWIST_FEAT_DIM:].reshape(-1, k, FT_STEPS, FT_DIM)
        wrench_embed = WrenchEncoder()(wrench)   # (B', K, WRENCH_EMBED_DIM)

        x = jnp.concatenate([twist, wrench_embed], axis=-1)
        # 1x1 input projection up to num_channels[0] BEFORE the temporal-block
        # stack -- matches contact_state_tcn.py's ContactStateTCN.input_proj
        # exactly (a real layer with its own weights, not a no-op reshape):
        # without it, the first TemporalBlock's declared in_channels
        # (num_channels[0], by construction on the torch side) never matches
        # its ACTUAL input width (TWIST_FEAT_DIM + WRENCH_EMBED_DIM), which
        # only surfaces as a hard shape error once real pretrained weights
        # are injected (a from-scratch Flax init doesn't care and silently
        # "works" with the wrong architecture).
        x = nn.Conv(features=self.num_channels[0], kernel_size=(1,))(x)
        for i, ch in enumerate(self.num_channels):
            x = _FlaxCausalTemporalBlock(ch, self.kernel_size, self.dilation_base ** i)(x)
        x = x[:, -1, :]   # causal: current (last) tick only, (B', channels[-1])

        out = nn.Dense(self.contact_embed_dim)(x)   # (B', contact_embed_dim)
        out = out.reshape(*batch_shape, self.contact_embed_dim)
        # Frozen: no gradient flows into this subtree from EITHER the actor's or
        # critic's loss, regardless of which one calls this encoder -- applied
        # at the output rather than via an optimizer mask, so it's unconditional
        # and doesn't depend on how the caller's optimizer/params are set up.
        return jax.lax.stop_gradient(out) if self.frozen else out


def normalize_pose_block(pose, mode: str):
    """The pose block of the state (last axis = _POSE_FEAT_DIMS[mode]) scaled so the state-range box wall is about +-1: x, y, z -> (v - centre) / half-width of place_config.STATE_RANGE_DEFAULT; the yaw
    pair [sin, cos] -> [sin / sin(wall), (cos - 1) / (1 - cos(wall))] with wall = the box's orientation range (6D: only x, y, z are scaled, the quaternion is left alone). Same shape. Raw meters would be
    +-0.05 at the wall, tiny next to the z-scored F/T and camera features (see PolicyInputConfig.pose_normalize)."""
    box = place_config.STATE_RANGE_DEFAULT
    lo, hi = np.asarray(box.position_lo, np.float32), np.asarray(box.position_hi, np.float32)
    centre, half = (hi + lo) / 2.0, (hi - lo) / 2.0
    if place_config.POSE_RELATIVE_TO_START:   # the pose is p_t - p_0: centre 0, fixed travel scale
        centre, half = np.zeros(3, np.float32), np.asarray(place_config.RELATIVE_POSE_SCALE, np.float32)
    wall = box.orientation_range
    n_pos = {"3D": 2, "4D": 3, "6D": 3}[mode]
    pos = (pose[..., :n_pos] - centre[:n_pos]) / half[:n_pos]
    if mode == "6D":
        return jnp.concatenate([pos, pose[..., n_pos:]], axis=-1)
    sin, cos = pose[..., n_pos:n_pos + 1], pose[..., n_pos + 1:n_pos + 2]
    return jnp.concatenate([pos, sin / np.sin(wall), (cos - 1.0) / (1.0 - np.cos(wall))], axis=-1)


# Current (unwindowed) MEASURED tip velocity appended after the pose (2026-12-01, place_config.VELOCITY_FEATURE): the finite difference of the sensed tip pose in the EEF-TARGET frame between
# two control ticks, the same frame and the same quantities as the pose block -- (vx, vy, vz, yaw rate) for 4D, (vx, vy, yaw rate) for 3D. It is the actual motion, not the commanded
# twist. A constant error of the pose reading cancels in the difference, so the velocity does not carry the calibration error. Zero on the first tick of an episode (no previous pose).
_VEL_FEAT_DIMS = {"3D": 3, "4D": 4}


def velocity_feature_dim(mode: str) -> int:
    """Width of the velocity block of the state for this action mode (0 when place_config.VELOCITY_FEATURE is off)."""
    if not place_config.VELOCITY_FEATURE:
        return 0
    if mode not in _VEL_FEAT_DIMS:
        raise ValueError(f"VELOCITY_FEATURE supports the 3D and 4D action modes, got {mode!r}")
    return _VEL_FEAT_DIMS[mode]


def target_frame_velocity(pose, prev_pose, dt: float, mode: str) -> np.ndarray:
    """``[vx, vy, vz, yaw_rate]`` (4D) or ``[vx, vy, yaw_rate]`` (3D) of the tip in the EEF-target frame, from this tick's and the previous tick's tip pose ``[x, y, z, rx, ry, rz]``
    (already composed into the target frame, as in assemble_state). Meters / s and rad / s; the yaw difference is wrapped to [-pi, pi]. All zeros when ``prev_pose`` is None."""
    n = _VEL_FEAT_DIMS[mode]
    if prev_pose is None:
        return np.zeros(n, np.float32)
    pose, prev_pose = np.asarray(pose, np.float64), np.asarray(prev_pose, np.float64)
    v = (pose[:3] - prev_pose[:3]) / dt
    yaw_rate = ((pose[5] - prev_pose[5] + np.pi) % (2.0 * np.pi) - np.pi) / dt
    out = [v[0], v[1], v[2], yaw_rate] if mode == "4D" else [v[0], v[1], yaw_rate]
    return np.asarray(out, np.float32)


def normalize_velocity_block(vel, mode: str):
    """The velocity block of the state divided by the maximum speeds (MAX_SPEED m/s per axis, MAX_ANGULAR_SPEED rad/s for the yaw rate), so a full-speed motion is about +-1. Same shape."""
    n = vel.shape[-1]
    scale = np.asarray([MAX_SPEED] * (n - 1) + [MAX_ANGULAR_SPEED], np.float32)
    return vel / scale


def _load_input_scaler(checkpoint_dir: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(mean, std, clip) of the z-score the pretrained ContactStateTCN was trained with (``scaler.pkl`` next to its ``model_final.pt``, written by contact_state_tcn.py's train_final).
    One value per per-tick feature ([twist(6), wrench(40*6)] = WINDOWED_TICK_DIM, the layout of _windowed_tick_features). Fixed constants: never refit during RL, so the encoder always sees
    inputs on the scale it was trained on (also while it is updated online)."""
    with open(Path(checkpoint_dir) / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    if scaler.get("method") != "zscore" or not scaler.get("center", True):
        raise ValueError(
            f"{checkpoint_dir}/scaler.pkl: expected a centered zscore scaler, got "
            f"method={scaler.get('method')!r} center={scaler.get('center')!r}")
    mean = np.asarray(scaler["mean_"], np.float32)
    std = np.asarray(scaler["std_"], np.float32)
    if mean.shape != (WINDOWED_TICK_DIM,) or std.shape != (WINDOWED_TICK_DIM,):
        raise ValueError(
            f"{checkpoint_dir}/scaler.pkl has {mean.shape[0]} features but the env's "
            f"per-tick [twist, wrench] features are {WINDOWED_TICK_DIM}.")
    clip = scaler.get("clip_value")
    return mean, std, float(clip) if clip is not None else float("inf")


def _offset_poses(state, next_state, key, *, pose_lo: int, mode: str, radius_xyz: float, max_yaw: float):
    """``state`` / ``next_state`` ``(..., D)`` with the SAME random pose offset added to the pose block of both, one draw per leading index (= per transition). The pose block starts at
    ``pose_lo``: 4D = [x, y, z, sin yaw, cos yaw], 3D = [x, y, sin yaw, cos yaw]. The xyz offset is uniform inside a ball (4D) or disc (3D) of radius ``radius_xyz``; the yaw offset is
    uniform in +-``max_yaw`` and is applied to the angle, so sin^2 + cos^2 stays 1. Velocity and contact blocks are untouched."""
    n_pos = {"3D": 2, "4D": 3}[mode]
    kdir, kr, kyaw = jax.random.split(key, 3)
    shape = state.shape[:-1]
    direction = jax.random.normal(kdir, shape + (n_pos,))
    direction = direction / jnp.maximum(jnp.linalg.norm(direction, axis=-1, keepdims=True), 1e-9)
    u = jax.random.uniform(kr, shape + (1,))
    radius = radius_xyz * u ** (1.0 / n_pos)             # uniform over the ball's volume (3D space) or the disc's area (x, y)
    eps = (direction * radius).astype(state.dtype)
    eps_yaw = jax.random.uniform(kyaw, shape, minval=-max_yaw, maxval=max_yaw)
    pose_hi = pose_lo + n_pos + 2

    def shift(x):
        pose = x[..., pose_lo:pose_hi]
        yaw = jnp.arctan2(pose[..., n_pos], pose[..., n_pos + 1]) + eps_yaw
        new = jnp.concatenate([pose[..., :n_pos] + eps, jnp.sin(yaw)[..., None], jnp.cos(yaw)[..., None]], axis=-1)
        return x.at[..., pose_lo:pose_hi].set(new.astype(x.dtype))
    return shift(state), shift(next_state)


class PoseOffsetAugment:
    """The learner's batch hook (``PlaceSmallEnv.batch_augment_fn``, read by training/mmt_online_rl.py::sample_rlpd): adds one random pose offset to each transition, the same on its state and
    next state (see place_config.PoseOffsetAugmentConfig). A fresh draw every call; the same code path as place_middle_cam's PoseOffsetAugment."""

    def __init__(self, cfg, mode: str, seed: int = 0):
        if mode not in ("3D", "4D"):
            raise ValueError(f"pose offset augmentation supports the 3D and 4D action modes, got {mode!r}")
        self.cfg, self.mode = cfg, mode
        self._key = jax.random.PRNGKey(seed)

    def __call__(self, batch):
        if not self.cfg.enabled:
            return batch
        self._key, key = jax.random.split(self._key)
        state, next_state = _offset_poses(
            jnp.asarray(batch["observations"]["state"]), jnp.asarray(batch["next_observations"]["state"]), key,
            pose_lo=WINDOWED_TICK_DIM * OBS_WINDOW_LEN, mode=self.mode,
            radius_xyz=float(self.cfg.radius_xyz), max_yaw=float(np.radians(self.cfg.max_yaw_deg)))
        return batch.copy({"observations": batch["observations"].copy({"state": state}),
                           "next_observations": batch["next_observations"].copy({"state": next_state})})


class PlaceStateEncoder(nn.Module):
    """Structure-aware state encoder for PlaceSmallEnv's state (see
    assemble_state): splits the flat state into its windowed [twist, wrench]
    block and the current (unwindowed) pose block, compresses the former
    through ContactStateEncoder into contact_latent, and concatenates
    [contact_latent, pose] -- the (contact_latent, pose) pair the policy
    treats as a Markovian state for the insertion task (see module
    docstring).

    One shared instance is used for BOTH the actor and critic (see
    src/ptr/training/mmt_online_rl.py::make_sac_state_agent's ``encoder_cls``
    parameter), matching hil-serl's own actor/critic-share-one-encoder
    convention rather than each having its own copy.

    Both ``frozen`` (a real Flax field, forwarded to ContactStateEncoder) and
    ``warmstart_checkpoint``/``warm_start`` (a plain ClassVar + staticmethod,
    NOT a Flax field -- see warm_start_encoder_params below, attached to this
    class right after its definition) read their defaults DIRECTLY from
    src/ptr/config/place_config.py's ContactStateEncoderConfig -- PLACE-ONLY
    tuning, edited there rather than exposed as CLI flags or constructor
    kwargs (same convention as PlaceRewardConfig/PlaceResetConfig). This
    keeps training/mmt_online_rl.py's make_sac_state_agent fully generic: it
    only ever asks "does encoder_cls know how to warm itself up?" via
    ``getattr(encoder_cls, "warmstart_checkpoint", None)`` -- nothing "place"
    or "contact state" ever needs to appear in that shared file.
    """
    frozen: bool = place_config.ENCODER_DEFAULT.frozen
    warmstart_checkpoint: ClassVar[str | None] = place_config.ENCODER_DEFAULT.warmstart
    # Learning-rate multiplier per encoder submodule, read generically by training/mmt_online_rl.py::make_sac_state_agent: the contact TCN is updated online at
    # ENCODER_DEFAULT.lr_scale x the critic's rate ("slow" updates). Empty when the encoder is frozen or the scale is 1.
    param_lr_scales: ClassVar[dict[str, float]] = (
        {"ContactStateEncoder_0": place_config.ENCODER_DEFAULT.lr_scale}
        if (not place_config.ENCODER_DEFAULT.frozen and place_config.ENCODER_DEFAULT.lr_scale != 1.0) else {})

    @nn.compact
    def __call__(self, observations, *args, **kwargs):
        s = observations["state"]
        # MmtOnlineRlEnv always exposes a singleton observation-horizon axis:
        # unbatched (1, D), batched (B, 1, D). It is structural, not a batch
        # dimension, and must be removed before producing the flat encoder
        # output expected by Policy/Critic: (E,) or (B, E), respectively.
        if s.ndim < 2 or s.shape[-2] != 1:
            raise ValueError(
                "PlaceStateEncoder expects state shape (1,D) or (B,1,D), "
                f"got {s.shape}")
        s = s[..., 0, :]

        windowed_size = WINDOWED_TICK_DIM * OBS_WINDOW_LEN
        windowed = s[..., :windowed_size].reshape(*s.shape[:-1], OBS_WINDOW_LEN, WINDOWED_TICK_DIM)
        mode = place_config.ACTION_DEFAULT.mode
        pose_dim = _POSE_FEAT_DIMS[mode]
        tail = s[..., windowed_size:]
        pose, vel = tail[..., :pose_dim], tail[..., pose_dim:]   # vel is empty without VELOCITY_FEATURE
        if place_config.POSE_NORMALIZE:
            pose = normalize_pose_block(pose, mode)   # the box wall = +-1 (see normalize_pose_block)
        if vel.shape[-1]:
            vel = normalize_velocity_block(vel, mode)   # the maximum speed = 1 (see normalize_velocity_block)
        if self.warmstart_checkpoint:
            # The pretrained TCN was trained on z-scored features (see _load_input_scaler): apply the SAME fixed z-score to the contact window, or its weights see twist ~100x too small
            # and an off-centre wrench. Only the contact window is scaled; the pose and velocity blocks are passed through as normalized above.
            mean, std, clip = _load_input_scaler(self.warmstart_checkpoint)
            windowed = jnp.clip((windowed - mean) / std, -clip, clip)

        tcn_cfg = _tcn_config_for_window(OBS_WINDOW_LEN)
        contact_latent = ContactStateEncoder(
            num_channels=tuple(tcn_cfg["num_channels"]), kernel_size=tcn_cfg["kernel_size"],
            dilation_base=tcn_cfg["dilation_base"], contact_embed_dim=place_config.ENCODER_DEFAULT.embed_dim,
            frozen=self.frozen)(windowed)
        return jnp.concatenate([contact_latent, pose, vel], axis=-1)


def pretrained_contact_encoder_params(checkpoint_dir) -> dict:
    """The Flax ContactStateEncoder parameters (numpy arrays, un-nested: the content of ``params["ContactStateEncoder_0"]``) converted from a contact_state_tcn.py ``train_final`` run
    directory (``model_final.pt``). Works for any window (one TemporalBlock per entry of ``_tcn_config_for_window(window)["num_channels"]``, e.g. 3 blocks for 20 ticks) and any
    ``embed_dim``; the run must match place_config.ENCODER_DEFAULT (obs_window_len, embed_dim)."""
    import torch
    from src.ptr.rewards.place import contact_state_tcn as tcn_module
    from src.ptr.rewards.place.classifier_common import ChannelLayerNorm

    checkpoint_dir = Path(checkpoint_dir)
    ckpt = torch.load(checkpoint_dir / "model_final.pt", map_location="cpu", weights_only=False)
    torch_model = tcn_module._build_model(
        ckpt["input_dim"], window=OBS_WINDOW_LEN, embed_dim=place_config.ENCODER_DEFAULT.embed_dim)
    torch_model.load_state_dict(ckpt["model_state_dict"])
    torch_model.eval()

    def conv_kernel(conv) -> np.ndarray:
        return np.transpose(conv.weight.detach().numpy(), (2, 1, 0))   # (out,in,k) -> (k,in,out)

    def dense_kernel(linear) -> np.ndarray:
        return linear.weight.detach().numpy().T   # (out,in) -> (in,out)

    def layer_norm_params(ln) -> dict:
        return {"scale": ln.weight.detach().numpy(), "bias": ln.bias.detach().numpy()}

    we = torch_model.wrench_encoder   # classifier_common.WrenchEncoder(norm="layer")
    conv_layers = [m for m in we.conv if isinstance(m, torch.nn.Conv1d)]
    norm_layers = [m for m in we.conv if isinstance(m, ChannelLayerNorm)]
    wrench_encoder_params = {}
    for i, (conv, cln) in enumerate(zip(conv_layers, norm_layers)):
        wrench_encoder_params[f"Conv_{i}"] = {
            "kernel": conv_kernel(conv), "bias": conv.bias.detach().numpy()}
        wrench_encoder_params[f"LayerNorm_{i}"] = layer_norm_params(cln.norm)
    wrench_encoder_params["Dense_0"] = {
        "kernel": dense_kernel(we.proj), "bias": we.proj.bias.detach().numpy()}

    tcn_cfg = _tcn_config_for_window(OBS_WINDOW_LEN)
    if len(torch_model.blocks) != len(tcn_cfg["num_channels"]):
        raise ValueError(f"{checkpoint_dir}: {len(torch_model.blocks)} TemporalBlocks but a window of {OBS_WINDOW_LEN} ticks needs {len(tcn_cfg['num_channels'])}.")
    contact_state_encoder_params = {
        "WrenchEncoder_0": wrench_encoder_params,
        "Conv_0": {"kernel": conv_kernel(torch_model.input_proj),
                   "bias": torch_model.input_proj.bias.detach().numpy()},
        "Dense_0": {"kernel": dense_kernel(torch_model.embed_proj),
                    "bias": torch_model.embed_proj.bias.detach().numpy()},
    }
    for b, block in enumerate(torch_model.blocks):
        temporal_block_params = {
            "Conv_0": {"kernel": conv_kernel(block.conv1.conv),
                       "bias": block.conv1.conv.bias.detach().numpy()},
            "LayerNorm_0": layer_norm_params(block.norm1.norm),
            "Conv_1": {"kernel": conv_kernel(block.conv2.conv),
                       "bias": block.conv2.conv.bias.detach().numpy()},
            "LayerNorm_1": layer_norm_params(block.norm2.norm),
        }
        if not isinstance(block.residual, torch.nn.Identity):
            temporal_block_params["Conv_2"] = {
                "kernel": conv_kernel(block.residual), "bias": block.residual.bias.detach().numpy()}
        contact_state_encoder_params[f"_FlaxCausalTemporalBlock_{b}"] = temporal_block_params
    return contact_state_encoder_params


def warm_start_encoder_params(agent, checkpoint_dir: str):
    """Load a pretrained rewards/place/contact_state_tcn.py ContactStateTCN
    checkpoint (``model_final.pt`` under ``checkpoint_dir``, as written by
    that module's ``train_final``) and inject its weights into ``agent``'s
    PlaceStateEncoder params, returning a NEW agent (params/target_params are
    immutable pytrees, so this doesn't mutate ``agent`` in place).

    Attached below as ``PlaceStateEncoder.warm_start`` (a staticmethod, not a
    bound instance method -- defined here rather than inside the class body
    only because it needs to exist as a name before it can be assigned to the
    class attribute). ``training/mmt_online_rl.py::make_sac_state_agent``
    calls it generically via ``encoder_cls.warm_start(agent, checkpoint)``
    whenever ``encoder_cls.warmstart_checkpoint`` is truthy -- see
    PlaceStateEncoder's docstring.

    Only ONE location needs patching, not two: confirmed empirically that
    actor and critic share the exact same encoder param subtree (Flax
    dedupes by submodule INSTANCE identity across one ``ModuleDict``/
    ``.init()`` traversal, since ``make_sac_state_agent`` passes one
    ``encoder_cls()`` instance to both ``Policy`` and ``Critic``) -- only
    ``params["modules_actor"]["encoder"]`` actually exists; there is no
    separate ``modules_critic["encoder"]`` copy to also update.

    Independent of ``frozen`` (see PlaceStateEncoder/ContactStateEncoder):
    this only sets the STARTING weights; whether they then receive gradients
    is decided separately by the encoder's own ``frozen`` field.

    Weight conversion: rather than hand-parsing the checkpoint's raw
    state_dict (awkward for the causal convs' ``weight_norm``-reparametrized
    weights), this loads the checkpoint into an actual instantiated PyTorch
    ContactStateTCN and reads each submodule's ``.weight``/``.bias``
    directly -- PyTorch's parametrize machinery makes ``.weight`` transparently
    return the weight_norm-computed EFFECTIVE tensor, so no manual
    weight_g/weight_v reconstruction is needed. LayerNorm affine params
    transfer directly (both sides use LayerNorm -- see this module's
    docstring for why that makes this an EXACT, not approximate, transfer);
    Conv/Dense KERNELS need a layout transpose: PyTorch is
    ``(out, in[, k])``, Flax is ``(k, in, out)``.
    """
    new_encoder_params = jax.tree_util.tree_map(
        lambda a: jnp.asarray(a, jnp.float32),
        {"ContactStateEncoder_0": pretrained_contact_encoder_params(checkpoint_dir)})

    def replace_encoder(params):
        return {**params, "modules_actor": {**params["modules_actor"], "encoder": new_encoder_params}}

    new_state = agent.state.replace(
        params=replace_encoder(agent.state.params),
        target_params=replace_encoder(agent.state.target_params))
    return agent.replace(state=new_state)


PlaceStateEncoder.warm_start = staticmethod(warm_start_encoder_params)


class PlaceSmallEnv(MmtOnlineRlEnv):
    """Placing task, self-contained (env config + reward + state/action assembly
    all in one place -- see module docstring). DRAFT -- see module docstring for
    what's still a placeholder."""

    # RL hyperparameters — override the training script's built-in flag defaults;
    # explicit CLI flags still win. (hil-serl DefaultTrainingConfig values, except
    # training_starts -- raised from the copied pick-task value of 100 since place's contact-rich
    # state needs more warmup transitions before the critic has anything meaningful
    # to learn from; critic_ensemble_size=10 with REDQ-style subsampling
    # (critic_subsample_size=2) -- the OPPOSITE choice from reach_pose, which found
    # M=2 subsampling measurably overestimated (predicted_qs ~40-44 against a ~33.3
    # theoretical ceiling at discount=0.97) and used mine-all-10 (subsample_size=0)
    # instead. Place tries M=2 here specifically to guard against Q-value DROP
    # (underestimation/pessimism), a different failure mode than reach_pose's
    # overestimation -- worth re-checking predicted_qs against the theoretical
    # ceiling here too once real data comes in, since it's an open question whether
    # this task's own dynamics land closer to one failure mode or the other.
    # cta_ratio=20 and temperature_init=1.0 are RLPD's
    # own published defaults (Ball et al. 2023 Table 1) -- this codebase had been
    # hardcoding temperature_init=1e-2 (100x lower), and reach_pose testing found
    # 1.0 gives faster, cleaner convergence with no observed downside -- though
    # reach_pose's temperature ALSO eventually ran away again later in training
    # regardless of this value (delayed, not prevented); no clip/cap exists yet
    # to bound that here, worth adding before trusting this on real hardware.
    # random_steps=1500: the actor's own uniform-random-action warmup (script
    # default 0, i.e. an untrained SAC policy's own sampling from step 1) --
    # gives the replay/demo buffers real action-space coverage on real hardware
    # before an as-yet-untrained policy starts steering exploration itself.
    # Independent of training_starts=3000 (when the LEARNER starts training,
    # not when the actor stops acting randomly); with both set, actor steps
    # 0-1499 are uniform-random and 1500-2999 are the untrained policy's own
    # samples, all still landing in the buffer before the learner ever trains.)
    hyperparams = dict(
        batch_size=256,
        cta_ratio=20,
        training_starts=3000,
        steps_per_update=50,
        critic_ensemble_size=10,
        critic_subsample_size=2,
        temperature_init=1.0,
        random_steps=1500,
    )
    # Pickled demo transitions for the demo buffer (fill after teleop demo collection).
    demo_paths: tuple[str, ...] = ()
    # Exposed as a class attr (not just a module constant) so callers that only have
    # the class -- e.g. tests/_common.py::print_env_setup(env, task) -- can read it
    # via getattr(task, "MAX_SPEED", None).
    MAX_SPEED = MAX_SPEED
    ACTION_MODE = place_config.ACTION_DEFAULT.mode
    FIXED_DOWNWARD_SPEED = FIXED_DOWNWARD_SPEED
    # This task's structure-aware Flax encoder (see PlaceStateEncoder above) --
    # read via getattr(task, "encoder_cls", <generic fallback>) in
    # src/ptr/training/mmt_online_rl.py::main(), same pattern as hyperparams/
    # demo_paths, so the training script never needs a --task-specific if/else.
    # Whether it's warm-started/frozen is entirely PlaceStateEncoder's OWN
    # business (its warmstart_checkpoint/frozen read place_config directly,
    # its warm_start staticmethod is called generically by
    # make_sac_state_agent) -- nothing else needed here on PlaceSmallEnv itself.
    encoder_cls = PlaceStateEncoder
    # Read via getattr(task, "policy_output_bias_init", None) in
    # training/mmt_online_rl.py::main() -- same generic-hook pattern as
    # encoder_cls/hyperparams/demo_paths, so this stays place-only without
    # any --task-specific branching in the shared training script. Z is
    # always action index 2 in both "4D" ([vx,vy,vz,yaw_rate]) and "6D"
    # ([vx,vy,vz,wx,wy,wz]); "3D" has no learned Z at all (see
    # PlaceActionConfig.fixed_downward_speed instead), so this is a no-op
    # there regardless of z_bias_init's value.
    policy_output_bias_init = (
        {2: place_config.ACTION_DEFAULT.z_bias_init}
        if place_config.ACTION_DEFAULT.mode in ("4D", "6D")
        and place_config.ACTION_DEFAULT.z_bias_init
        else None)
    # Read via getattr(task, "base_policy_fn", None) by
    # training/mmt_online_rl_residual.py -- the one entry point that wraps
    # the env in envs/mmt_online_rl_env.py::ResidualActionWrapper. A plain
    # module-level function assigned here (not a method -- no bound `self`),
    # same convention as encoder_cls above.
    base_policy_fn = bang_bang_attractor_action

    # Read via getattr(task, "batch_augment_fn", None) in training/mmt_online_rl.py::main(): the learner's pose-offset augmentation (PoseOffsetAugmentConfig), None when off.
    batch_augment_fn = (PoseOffsetAugment(place_config.POSE_OFFSET_AUGMENT_DEFAULT, place_config.ACTION_DEFAULT.mode)
                        if place_config.POSE_OFFSET_AUGMENT_DEFAULT.enabled else None)

    def __init__(
        self,
        arm: str = "right",
        fake_env: bool = False,
        zzk_api_client_path: str | None = None,
        robot_hostname: str = "localhost",
        robot_port: int = 8888,
        enable_compliance: bool = True,
        resume_signal_path: str | None = None,
        render_reward: bool = True,
        visualize_pose_action: bool = True,
        calibrate_on_first_reset: bool = True,
    ):
        # Captured once per process/env construction, matching the rest of
        # place_config's edit-config-then-restart convention.
        self.action_config = place_config.ACTION_DEFAULT
        if abs(self.action_config.fixed_downward_speed) > MAX_SPEED:
            raise ValueError(
                "Place fixed_downward_speed exceeds MAX_SPEED: "
                f"{self.action_config.fixed_downward_speed} vs {MAX_SPEED}")
        if self.action_config.max_orientation_hold_rate > MAX_ANGULAR_SPEED:
            raise ValueError(
                "Place max_orientation_hold_rate exceeds MAX_ANGULAR_SPEED: "
                f"{self.action_config.max_orientation_hold_rate} vs {MAX_ANGULAR_SPEED}")

        # Force-based safety (see step()) reads off the tared wrench -- have the expert
        # zero the F/T sensor (no load/contact on the gripper) BEFORE anything else, so
        # every reading for the rest of this run has a valid, known-zero baseline.
        if not fake_env:
            print(
                "\n" + "=" * 72 +
                "\n  Please TARE the force/torque sensor now (gripper unloaded, no "
                "contact)."
                "\n" + "=" * 72)
            while input("F/T sensor tared? type 'yes' to continue: ").strip().lower() != "yes":
                pass

            # Neither of these is exposed in the ZZK status for this side to verify
            # remotely (mmt_zebase's teleop_module reads them once from teleop_config
            # at process start; the visualizer's "Teleop" window can change them live,
            # but the change is local to that window, not serialized back into
            # receive_status()) -- so, like the tare above, this can only be a manual
            # confirmation. Both matter for interventions to behave like the policy:
            # "Use Gripper Tip As TCP" must match cfg.tcp="gripper_tip" (else teleop's
            # chassis_T_tcp_reference/chassis_V_tcp -- what normalize_action() reads
            # back as the intervention twist -- is in the WRONG frame relative to what
            # the policy commands), and "Enable Compliance" must match this env's own
            # enable_compliance so the arm responds the same way (admittance-compliant)
            print(
                "\n" + "=" * 72 +
                "\n  Please confirm the mmt_zebase visualizer's \"Teleop\" window has:"
                "\n    - \"Use Gripper Tip As TCP\" CHECKED (matches this env's "
                "tcp='gripper_tip')"
                "\n    - \"Enable Compliance\" CHECKED (matches enable_compliance="
                f"{enable_compliance})"
                "\n  then click \"Publish Configuration\" if you changed either."
                "\n" + "=" * 72)
            while input("Teleop TCP + compliance confirmed? type 'yes' to continue: "
                       ).strip().lower() != "yes":
                pass

        config = MmtEnvConfig(
            # fixed-horizon [twist,wrench] window + current (unwindowed) pose, see
            # assemble_state -- pose dim depends on action mode (_POSE_FEAT_DIMS).
            state_dim=(WINDOWED_TICK_DIM * OBS_WINDOW_LEN +
                      _POSE_FEAT_DIMS[self.action_config.mode] +
                      velocity_feature_dim(self.action_config.mode)),
            # 3D/4D/6D contract comes from place_config.ACTION_DEFAULT;
            # denormalize_action always returns a full six-dimensional twist.
            arm_action_dim=_ACTION_DIMS[self.action_config.mode],
            # In 3D/4D Place performs geometric two-DoF tilt hold inside
            # denormalize_action while adding policy yaw about chassis +Z. In
            # 6D the policy owns the full twist. Either way, the base class's
            # all-axis orientation-hold intent is deliberately disabled.
            hold_ee_orientation=False,
            orientation_hold_gain=self.action_config.orientation_hold_gain,
            max_orientation_hold_rate=self.action_config.max_orientation_hold_rate,
            command_mode="velocity",                 # -> send_command() (reference TWIST to the
                                                     #    admittance controller)
            gripper_control="fixed",                 # contact/magnetic grasp; no gripper action
            arm=arm,
            control_hz=5.0,
            max_traj_length=100,
            # Gripper is NOT touched by reset() at all (see _reset_robot()): the
            # operator engages it once, manually, before starting the run, and it
            # stays engaged/untouched across every episode -- arm_gripper_on_reset
            # left at its default (False) since there is no reset-time gripper cycle.
            reset_settle_seconds=1.0,
            # online_rl_reset_wait_seconds left at MmtEnvConfig's own default (25s) --
            # reset_base_to_start()'s ONE-TIME base positioning reads it; speed
            # doesn't matter there, but it must floor at 25s to actually let the
            # base finish driving (see that field's docstring). The per-episode
            # reset below overrides its own wait -- see EPISODE_RESET_WAIT_SECONDS.
            # PER-EPISODE reset is ARM-ONLY (reset_base=False) -- the mobile base
            # is positioned ONCE, before the online RL loop starts, via
            # reset_base_to_start() (RESET_APPROACH_BASE_FRAME then
            # RESET_FINAL_BASE_FRAME), then stays fixed for the whole run.
            # reset_base_pose_named_frame is therefore unused per-episode
            # (reset_base_arm() only reads it when reset_base is True) -- left
            # at MmtEnvConfig's default; reset_base_to_start() passes the two
            # frames it needs directly.
            reset_base=False,
            reset_arm=True,
            reset_posture_name=place_config.RESET_DEFAULT.reset_posture_name,   # target of reset_base_to_start()'s planned move only (the per-episode reset has none; ptr_top_down_right_only)
            # The held part + its dominant arm, attached for the duration of the
            # arm-move reset below (see GRASPED_OBJECT_NAME's docstring).
            grasped_object_name=GRASPED_OBJECT_NAME,
            grasped_object_dominant_arm_part_name=f"{arm}_arm",
            # Inert steady-state default -- _reset_robot() always overrides
            # arm_move_phases explicitly via _arm_move_phases_for_reset(),
            # selecting CALIBRATING_ARM_MOVE_PHASES or this one per-call.
            arm_move_phases=RESET_ARM_MOVE_PHASES,
            demonstration_name=DEMONSTRATION_NAME,
            # MmtOnlineRlEnv._is_safe()'s inherited workspace latch is disabled for
            # place (workspace_half_extent left at its MmtEnvConfig default of None,
            # so reset() never calls _set_relative_workspace(); workspace_lo/hi
            # explicitly None here too, overriding MmtEnvConfig's own +/-0.5 m
            # default, so _is_safe()'s "is not None" guard skips the check
            # entirely) -- this class's own _within_state_range() (STATE_RANGE/
            # ORIENTATION_RANGE below) is the single source of truth for place's
            # position/orientation safety envelope instead. The two used to
            # overlap with DIFFERENT half-widths (this box tighter at 0.15 m than
            # STATE_RANGE's 0.3 m), which made STATE_RANGE's position check
            # unreachable dead code -- keeping only one avoids that.
            workspace_lo=None,
            workspace_hi=None,
            resume_signal_path=resume_signal_path,
            # Live reward viz (see envs/mmt_online_rl_env.py + rewards/reward_ipc.py +
            # tests/reward_viewer_while_learning.py) -- ON by default: watching the
            # reward while training runs is cheap (never blocks the control loop) and
            # useful by default, not something to opt into per run.
            render_reward=render_reward,
        )
        # Pretrained StatefulGRU insertion-detection classifier -- see
        # rewards/place/place_success_classifier_state.py. All tuning lives in
        # src/ptr/config/place_config.py. Optionally
        # wrapped in PlaceDistanceShapedReward (see that class's own
        # docstring) -- opt-in per place_config.DEFAULT.use_distance_shaping,
        # off by default (reward_fn is then just the classifier, unchanged).
        _classifier = PlaceSuccessClassifier(
            arm=arm,
            checkpoint_path=place_config.DEFAULT.checkpoint_path,
            device=place_config.DEFAULT.device,
            success_prob_threshold=place_config.DEFAULT.success_prob_threshold,
            success_window=place_config.DEFAULT.success_window,
            grace_period_seconds=place_config.DEFAULT.grace_period_seconds,
            reward_mode=place_config.DEFAULT.reward_mode,
            # See PlaceRewardConfig.use_pose: only this task's checkpoint
            # decides whether pose is actually fed in -- _eef_target_T_chassis
            # is this file's own Δ-corrected target-frame pose (same one
            # assemble_state() uses), so PlaceSuccessClassifier.success_probability()
            # can compose it against the live gripper-tip pose each step.
            target_pose_fn=_eef_target_T_chassis if place_config.DEFAULT.use_pose else None,
        )
        reward_fn = (
            PlaceDistanceShapedReward(
                _classifier, arm=arm,
                weight=place_config.DEFAULT.distance_reward_weight,
                include_z=place_config.DEFAULT.distance_include_z)
            if place_config.DEFAULT.use_distance_shaping else _classifier)
        super().__init__(
            config, fake_env=fake_env,
            reward_fn=reward_fn,
            state_fn=assemble_state, action_fn=denormalize_action, intervene_fn=normalize_action,
            zzk_api_client_path=zzk_api_client_path,
            robot_hostname=robot_hostname, robot_port=robot_port,
            enable_compliance=enable_compliance,
        )
        # Previous tick's gripper-tip quaternion, for _sign_continuous_quat's
        # continuity check -- None until the first assemble_state() call each
        # episode, reset alongside _prev_pose in reset().
        self._prev_quat: np.ndarray | None = None
        # Previous tick's tip pose in the EEF-target frame, for the measured-velocity feature (see target_frame_velocity); None until the first assemble_state() of an episode.
        self._prev_target_pose: np.ndarray | None = None
        # Start pose (target frame) of the episode for POSE_RELATIVE_TO_START; None until the first assemble_state() of an episode.
        self._start_target_pose: np.ndarray | None = None
        self._seat_calibrated = False                    # see _calibrate_seat_target()
        self._seat_pose: np.ndarray | None = None        # raw chassis-frame gripper-tip pose read at the seat prompt (the base stays parked); used by the seat-pose reset
        self._seat_bias_center = np.zeros(3)             # chassis-frame offset added to the reset's target-bias center
        # Fixed-horizon observation window (see assemble_state) -- cleared and
        # re-padded each episode in reset().
        self._obs_window: deque = deque(maxlen=OBS_WINDOW_LEN)
        # mobile_base_calibration_count right after reset_base_to_start() moved the base (None if
        # this process never moved it). Any calibration from before that move is stale, so
        # _require_valid_calibration() demands the count advance past it -- i.e. the operator
        # re-ran "Calibrate Mobile Base" in the visualizer's Online RL Reset UI.
        self._calibration_count_at_base_move: int | None = None
        # No longer used (kept so the old attribute readers stay valid): the reset never forces a calibration now.
        # calibrate_on_first_reset is accepted for the old callers but ignored: this env follows place_middle (no calibration in the reset, a valid one is required).
        self._base_calibration_pending = False
        # Edge-triggers the diagnostic print in _log_state_range_transition()
        # -- True so entering "out of range" on the very first step of a
        # run/episode also prints (there's no earlier "in range" tick to
        # compare against). _state_out_of_range_streak counts consecutive
        # out-of-range steps, for the periodic "still out of range" reminder
        # -- see that method's docstring for why a plain edge-trigger alone
        # isn't enough here.
        self._last_state_in_range = True
        self._state_out_of_range_streak = 0

        # Base class's own construction-time chassis-frame capture. Kept
        # exactly as-is: _roll_pitch_hold_velocity() reads reset_ee_orientation
        # directly for the tilt-hold ACTION, which genuinely needs a chassis-
        # frame reference, captured once before any reset ever runs, same as
        # every other task using this base class. Unrelated to
        # _within_state_range()'s jig-target-frame safety box below, which
        # uses a fixed constant (the jig-target annotation's own origin), not
        # a captured reading -- see that method's docstring.
        if not self.fake_env:
            self._poll_status()
            self._reset_ee_orientation = (
                self.current_ee_pose()[3:self.cfg.pose_dim].astype(np.float32))
            self._reset_ee_position = self.current_ee_pose()[:3].astype(np.float32)

        # Live debug viz: jig-target-frame EE pose + the twist actually sent, for
        # a SEPARATE viewer process -- see _maybe_publish_pose_action_frame() and
        # tests/pose_action_viewer_while_learning.py. ON by default: cheap
        # (non-blocking, see reward_ipc.py's docstring) and useful by default,
        # same rationale as render_reward above. Only constructed on a real robot
        # (fake_env has no per-step status to publish anything from).
        self._pose_action_viz_publisher = None
        if not fake_env and visualize_pose_action:
            self._pose_action_viz_publisher = _reward_ipc.RewardVizPublisher(
                address=POSE_ACTION_VIZ_ADDRESS)
            logging.info(
                "Live pose/action viz publisher started on %s -- run "
                "tests/pose_action_viewer_while_learning.py to watch it.",
                POSE_ACTION_VIZ_ADDRESS)

    def close(self) -> None:
        """Extends MmtOnlineRlEnv.close() (stop command + reward viz publisher)
        to also close the pose/action viz publisher -- the base class knows
        nothing about it, so this can't be a plain hook there."""
        super().close()
        if self._pose_action_viz_publisher is not None:
            self._pose_action_viz_publisher.close()

    def _reset_robot(self, target_bias_override: tuple[float, ...] | None = None) -> tuple[float, ...] | None:
        """PLACE-SPECIFIC reset sequence -- ARM-ONLY (the mobile base is fixed
        for the whole run once positioned -- see reset_base_to_start(), called
        ONCE before the online RL loop starts, NOT from here). No gripper
        cycling either way (see below). Two top-level modes
        (``place_config.RESET_DEFAULT.reset_mode``):

          "auto"   -- reset_base_arm() runs whichever arm_move_phases
                     _arm_move_phases_for_reset() selects for THIS reset
                     (CALIBRATING_ARM_MOVE_PHASES -- back off from contact,
                     return to posture, re-approach via the recorded
                     demonstration WITH calibration -- or the reduced
                     RESET_ARM_MOVE_PHASES -- back off, re-approach directly,
                     no calibration -- see the constant right below this
                     block for when each applies), waiting either
                     EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION or
                     EPISODE_RESET_WAIT_SECONDS accordingly (not cfg.
                     online_rl_reset_wait_seconds -- see that field's
                     docstring), THEN settle (cfg.reset_settle_seconds). The
                     normal, semi-automated flow. This REPLACES the old
                     _reset_phase1() + plain reset_base_arm() two-step (both
                     phase sequences' first phase already does what
                     _reset_phase1()'s "heuristic" mode did, just server-side)
                     -- _reset_phase1() is no longer called from here, kept
                     only for manual/debugging use (see its own docstring).
          "manual" -- skip all of the above; see _reset_manual().

        The object is assumed already grasped (magnet ON) BEFORE the run starts
        (the operator engages it once, manually) and stays engaged/untouched
        across every episode, so there is nothing for reset() to do to the
        gripper under either mode -- unlike the pick task's reset, which
        releases/re-engages every episode because pick drops and re-grasps a
        fresh object each time.

        Under "auto", the reset NEVER forces a calibration (2026-12-01, as place_middle): it first
        calls _require_valid_calibration(), which raises unless a valid calibration exists and is newer
        than the last reset_base_to_start() -- the operator calibrates from the visualizer's Online RL
        Reset UI. A calibrating reset (CALIBRATING_ARM_MOVE_PHASES, via _arm_move_phases_for_reset())
        happens only if PlaceResetConfig.calibrate_every_episode is True (default False) or the
        PTR_CALIBRATE_EVERY_EPISODE=1 environment variable is set (eval/baseline flag); then no earlier
        calibration is required, since every reset calibrates first. See
        _confirm_mobile_base_calibration(), which raises rather than continuing if a requested
        calibration didn't land. assemble_state() depends on a valid calibration -- see its own
        docstring. Every episode reset otherwise uses the reduced RESET_ARM_MOVE_PHASES.

        ``target_bias_override``, if given, is used as the NOMINAL bias instead of
        calling ``_sample_target_bias()`` (the seat calibration's offset is added on top of either, when the seat prompt ran) -- lets a caller (via ``reset()``'s
        own ``options={"target_bias": ...}``, see that method) replay the
        EXACT same randomized initial configuration on a later reset, e.g. to
        run two different policies from the same start for a paired A/B
        comparison Returns the
        target_bias actually used (``None`` under ``reset_mode == "manual"``,
        which has no bias concept at all) so a caller can capture ONE
        randomly-sampled reset's bias and feed it back in as the override on
        a subsequent reset."""
        reset_cfg = place_config.RESET_DEFAULT
        if reset_cfg.reset_mode == "manual":
            self._reset_manual()
            return None
        cfg = self.cfg
        # Mobile-base calibration at THIS reset (the real-world deployment test: calibrate, then the demonstration-based
        # reset, then the policy): PTR_CALIBRATE_EVERY_EPISODE "1" on / "0" off overrides the config flag
        # PlaceResetConfig.calibrate_every_episode (False). Off = the reset never calibrates and instead checks that a
        # valid, fresh calibration exists (made from the visualizer). On = every reset runs the calibrating
        # demonstration move, so no earlier calibration is needed.
        cal_flag = os.environ.get("PTR_CALIBRATE_EVERY_EPISODE")
        request_calibration = (
            (reset_cfg.calibrate_every_episode if cal_flag not in ("0", "1") else cal_flag == "1")
            and not getattr(self, "fake_env", False))
        if not request_calibration:
            self._require_valid_calibration()   # the reset never forces a calibration; it checks that one is valid and fresh
        previous_calibration_count = (
            (self._status or {}).get("mobile_base_calibration_count", -1))
        seat_flag = os.environ.get("PTR_SEAT_CALIBRATION")   # "1" on / "0" off overrides the config flag
        if (reset_cfg.seat_calibration_prompt if seat_flag not in ("0", "1") else seat_flag == "1") and not self._seat_calibrated:
            self._calibrate_seat_target()
        nominal_bias = (
            target_bias_override if target_bias_override is not None
            else self._sample_target_bias())
        if seat_pose_reset_enabled(reset_cfg) and not getattr(self, "fake_env", False):
            reset_to_seat_pose(self, nominal_bias, EPISODE_RESET_WAIT_SECONDS, lift_position=reset_cfg.seat_reset_lift_position)
            return tuple(float(v) for v in nominal_bias)
        # The seat calibration's chassis-frame offset moves EVERY start (random draw or start-list row) to the true seat; the nominal bias (what is returned and can be replayed) does not contain it.
        target_bias = tuple(float(v) for v in np.asarray(nominal_bias, np.float64) + np.concatenate([self._seat_bias_center, np.zeros(3)]))
        self.reset_base_arm(
            wait_seconds=(EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION
                         if request_calibration else EPISODE_RESET_WAIT_SECONDS),
            arm_move_phases=_arm_move_phases_for_reset(request_calibration, target_bias))
        if request_calibration:
            self._confirm_mobile_base_calibration(previous_calibration_count)
        time.sleep(max(0.0, cfg.reset_settle_seconds))
        return tuple(float(v) for v in nominal_bias)

    def _calibrate_seat_target(self) -> None:
        """Once per process, at the first reset (config flag ``seat_calibration_prompt``, default on; PTR_SEAT_CALIBRATION=0/1 overrides): the operator teleoperates the held object into the seat and types 'yes'; this reads
        the Δ-corrected seated tip pose, then applies seat_calibration(): EEF target xyz := the seated position (in place, so every reader of DEMONSTRATED_CHASSIS_T_EEF_TARGET sees it: the jig frame and the state box are the true seat)
        and the chassis-frame offset is added to the reset's target-bias center. Lives in this process only; nothing is written to the config files (the values are printed). Needs a valid mobile-base calibration."""
        if getattr(self, "fake_env", False):
            print("Seat calibration skipped (no robot connection).")
            self._seat_calibrated = True
            return
        while True:
            print(
                "\n" + "=" * 72 +
                "\n  SEAT CALIBRATION: teleoperate the held object into the SEATED (inserted) configuration,"
                "\n  then release the push (no extra force) and keep the arm still."
                "\n  (A valid mobile-base calibration is needed: calibrate in the visualizer first, or set PTR_SEAT_CALIBRATION=0.)"
                "\n" + "=" * 72)
            while input("Object seated and still? type 'yes' to read the pose: ").strip().lower() != "yes":
                pass
            self._poll_status()
            status = self._status or {}
            if not status.get("mobile_base_calibration_valid", False):
                raise RuntimeError("Seat calibration needs a valid mobile-base calibration (mobile_base_calibration_valid=False): calibrate in the visualizer first, or set PTR_SEAT_CALIBRATION=0.")
            delta = np.asarray(status.get("chassis_T_demonstrated_chassis", np.zeros(6)), np.float64)
            result = seat_calibration(delta, self.current_ee_pose(), DEMONSTRATED_CHASSIS_T_EEF_TARGET)
            if float(np.linalg.norm(result["offset"])) > SEAT_CALIBRATION_MAX_OFFSET:
                print(f"The seated position is {np.linalg.norm(result['offset']) * 1000:.0f} mm from the configured target "
                      f"(limit {SEAT_CALIBRATION_MAX_OFFSET * 1000:.0f} mm) -- not applied. Seat the object again.")
                continue
            break
        old_target = DEMONSTRATED_CHASSIS_T_EEF_TARGET.copy()
        self._seat_pose = np.asarray(self.current_ee_pose(), np.float64).copy()
        DEMONSTRATED_CHASSIS_T_EEF_TARGET[:] = result["new_target"]
        self._seat_bias_center = result["chassis_bias"]
        self._seat_calibrated = True
        e, b, rd = result["offset"], result["chassis_bias"], result["rotation_diff_deg"]
        print(
            "\n" + "=" * 72 +
            "\n  SEAT CALIBRATION APPLIED (this process only; nothing written to the config):"
            f"\n    seated tip pose, demonstrated-chassis frame: {format_floats(result['seated'][:3])} m, rpy {format_floats(np.degrees(result['seated'][3:]))} deg"
            f"\n    configured seat target was:                 {format_floats(old_target[:3])} m"
            f"\n    offset e (seated - configured):             {format_floats(e * 1000)} mm   (|e| = {np.linalg.norm(e) * 1000:.1f} mm)"
            f"\n    reset target-bias center added (chassis):   {format_floats(b * 1000)} mm"
            f"\n    new EEF target xyz:                         {format_floats(result['new_target'][:3])} m"
            f"\n    tool orientation vs configured (not applied): roll/pitch/yaw {format_floats(rd)} deg"
            f"\n    config line to keep it: demonstrated_chassis_t_eef_target = {tuple(round(float(v), 6) for v in result['new_target'])}"
            "\n" + "=" * 72)

    def _sample_target_bias(self) -> tuple[float, ...]:
        """Sample a random bias for this reset's "demonstration" phase final
        target (``[x, y, z, roll, pitch, yaw]`` -- see
        ``envs/mmt_online_rl_env.py::ArmMovePhase.target_bias`` for the
        authoritative per-component FRAME detail: xyz is a chassis-frame
        POSITION offset, rpy is a GRIPPER-TIP-LOCAL orientation tilt applied
        in place -- the two are independent, randomizing yaw never perturbs
        x/y/z), for domain-randomizing where the reset actually lands each
        episode. Each of the
        6 components is drawn independently, uniform in ``[-r, r]`` for that
        axis's own entry in ``random_target_bias_xyz_range``/
        ``random_target_bias_rpy_range`` (see ``PlaceResetConfig`` -- e.g.
        ``xyz_range=(0.01, 0.01, 0.0)`` randomizes X/Y but leaves Z exactly
        0). No-op (returns all zeros, i.e. no bias) unless
        ``random_target_bias_reset`` and at least one of the 6 range entries
        is nonzero. Uses ``self.np_random`` (seeded by
        ``super().reset(seed=...)``, called before ``_reset_robot()``), not a
        fresh RNG, so episodes are reproducible under a seed -- same
        convention as ``MmtOnlineRlEnv._randomize_base()``.

        The raw sample is then masked down to ``self.action_config.mode``'s
        OWN degrees of freedom, via ``_INTERVENTION_COMPONENTS[mode]`` -- the
        SAME per-mode index set ``normalize_action`` uses to project a
        server-side intervention onto the policy's action manifold. A
        direction the policy cannot itself command (e.g. Z in "3D" mode,
        fixed at ``fixed_downward_speed``; roll/pitch in "3D"/"4D", held by
        the geometric tilt hold) would otherwise bias every reset in a way
        nothing in the action space can correct for, silently confounding
        the learned policy -- zeroing those components regardless of the
        configured ranges keeps the randomization aligned with whatever the
        policy actually controls, no matter how the ranges themselves are
        set."""
        reset_cfg = place_config.RESET_DEFAULT
        no_bias = (0.0,) * 6
        xyz_range = np.asarray(reset_cfg.random_target_bias_xyz_range, np.float64)
        rpy_range = np.asarray(reset_cfg.random_target_bias_rpy_range, np.float64)
        # FIXED center (PlaceResetConfig.random_target_bias_xyz_center, chassis frame): applies on every reset,
        # whether or not the random draw is on; only the draw around it is gated by random_target_bias_reset.
        center = np.concatenate([np.asarray(reset_cfg.random_target_bias_xyz_center, np.float64), np.zeros(3)])
        random_on = reset_cfg.random_target_bias_reset and (np.any(xyz_range) or np.any(rpy_range))
        if not random_on and not np.any(center):
            return no_bias
        enabled = _INTERVENTION_COMPONENTS[self.action_config.mode]
        mask = np.zeros(6, bool)
        mask[enabled] = True
        # Mask only the RANDOM part (directions the policy cannot command); the fixed center survives in every mode.
        full_range = np.concatenate([xyz_range, rpy_range])
        draw = (np.where(mask, self.np_random.uniform(-full_range, full_range), 0.0)
                if random_on else np.zeros(6))
        bias = center + draw
        print(f"Demonstration-move target bias ({self.action_config.mode} "
              f"action space): xyz={format_floats(bias[:3])} m "
              f"rpy={format_floats(np.degrees(bias[3:]))} deg")
        return tuple(float(v) for v in bias)

    def _require_valid_calibration(self) -> None:
        """Raise unless the mobile-base calibration is valid AND newer than the last base move.

        The per-episode reset never calibrates (2026-12-01, as place_middle), but its "demonstration"
        stage targets Δ * (demonstrated arm-tip pose) with Δ = chassis_T_demonstrated_chassis, which
        mmt_zebase silently takes as identity if no calibration ever ran. So refuse to move:
          * mobile_base_calibration_valid must be true, and
          * if reset_base_to_start() moved the base in this process, mobile_base_calibration_count
            must have advanced since (a calibration from the old base placement is stale).
        Calibrate from the visualizer's Online RL Reset UI ("Calibrate Mobile Base") first."""
        self._poll_status()   # fresh status: the flags below are read from it
        status = self._status or {}
        if not status.get("mobile_base_calibration_valid"):
            raise RuntimeError(
                "Mobile-base calibration is not valid (mobile_base_calibration_valid=False). Run "
                "'Calibrate Mobile Base' in the visualizer's Online RL Reset UI, then retry -- the "
                "per-episode reset never calibrates.")
        count = status.get("mobile_base_calibration_count", 0)
        at_move = self._calibration_count_at_base_move
        if at_move is not None and count <= at_move:
            raise RuntimeError(
                "The base was repositioned by reset_base_to_start() but the mobile-base calibration "
                f"count has not advanced (still {count}) -- the current calibration is from the "
                "old base placement. Run 'Calibrate Mobile Base' in the visualizer's Online RL "
                "Reset UI, then retry.")

    def _confirm_mobile_base_calibration(self, previous_count: int) -> None:
        """Called from _reset_robot() right after a reset_base_arm() call
        whose "demonstration" phase requested calibration. reset_base_arm()
        already polled status just before returning, so self._status is
        fresh here -- no extra poll needed (unlike _estimate_object_pose(),
        which has no fixed wait of its own to piggyback on).

        Raises rather than silently continuing on a stale/identity
        correction: mobile_base_calibration_valid/_count exist specifically
        so a caller can never mistake "no calibration has run yet" for "the
        correction is identity because that's really where the jig is" --
        see MobileBaseCalibrationResult's docstring. This same
        mobile_base_calibration_valid flag is also what _within_state_range()
        gates on directly, every step -- there is nothing else to capture
        here: unlike the base class's reset_ee_position/reset_ee_orientation,
        the jig-target-frame safety reference is a fixed constant (the
        annotation's own origin), not something derived from a live reading.
        """
        status = self._status or {}
        new_count = status.get("mobile_base_calibration_count", previous_count)
        if new_count == previous_count:
            raise RuntimeError(
                "Mobile-base calibration was requested this reset but "
                "mobile_base_calibration_count did not advance -- check the "
                "mmt_zebase terminal / pose-estimation module.")
        if not status.get("mobile_base_calibration_valid"):
            raise RuntimeError(
                "Mobile-base calibration attempt failed "
                "(mobile_base_calibration_valid=False) -- cannot trust "
                "chassis_T_demonstrated_chassis (Δ) without a successful "
                "calibration, so _eef_target_T_chassis() has nothing valid to "
                "compute state/safety/viz from; check the mmt_zebase terminal "
                "for the pose-estimation failure before retrying.")

    def reset_base_to_start(self) -> None:
        """ONE-TIME setup: position the mobile base before starting the online RL
        loop -- NOT part of the per-episode reset() cycle (see _reset_robot(),
        which is arm-only and keeps the base fixed). Call this exactly once,
        before training starts (or whenever the base needs repositioning from
        scratch) -- calling it again mid-run would just needlessly redrive the
        base.

        Two stages via reset_base_arm() (the second repeated
        NUM_FINAL_APPROACH_ATTEMPTS times -- see that constant's docstring for
        why: a single DriveTo to RESET_FINAL_BASE_FRAME wasn't accurate enough
        on real hardware, and this pose matters far more than the first
        stage's, since every per-episode arm-only reset assumes it's fixed and
        exact for the rest of the run):
          1. A full base+arm move to RESET_APPROACH_BASE_FRAME +
             cfg.reset_posture_name -- a coarse approach. Once.
          2. A base-only move to RESET_FINAL_BASE_FRAME -- a closer, final
             approach, with the arm left exactly where stage 1 put it.
             Repeated NUM_FINAL_APPROACH_ATTEMPTS times in a row: each repeat
             starts from wherever the previous one actually landed (much
             closer than stage 1's starting point), so repeated short
             corrections converge tighter than trusting a single attempt.

        All calls override arm_move_phases=() -- a plain collision-free planned
        move to cfg.reset_posture_name, NOT either per-episode arm_move_phases
        variant (both would also be invalid here: each has a "demonstration"
        phase requiring reset_base=False, and stage 1 above needs
        reset_base=True). cfg.grasped_object_name is NOT overridden -- if the
        part happens to already be grasped by the time this runs, attaching it
        is harmless (and correct) for stage 1's arm move; if not, attaching a
        name with nothing physically there yet just leaves an unused reference,
        also harmless.

        Bracketed by the charger unplug/replug gates -- see
        MmtOnlineRlEnv._confirm_charger_unplugged()/_remind_charger_replugged().

        Records mobile_base_calibration_count at the end: any earlier calibration was measured
        against the OLD base placement, so the next per-episode _reset_robot() requires a newer
        one (see _require_valid_calibration()).
        """
        self._confirm_charger_unplugged()
        self.reset_base_arm(                                    # stage 1: coarse approach
            reset_base_pose_named_frame=RESET_APPROACH_BASE_FRAME,
            reset_base=True, reset_arm=True, arm_move_phases=())
        for attempt in range(NUM_FINAL_APPROACH_ATTEMPTS):        # stage 2: repeated final approach
            print(f"[PlaceSmallEnv] Final approach to '{RESET_FINAL_BASE_FRAME}': "
                 f"attempt {attempt + 1}/{NUM_FINAL_APPROACH_ATTEMPTS}...")
            self.reset_base_arm(
                reset_base_pose_named_frame=RESET_FINAL_BASE_FRAME,
                reset_base=True, reset_arm=False, arm_move_phases=())
        self._calibration_count_at_base_move = int(
            (self._status or {}).get("mobile_base_calibration_count", 0))
        print("[PlaceSmallEnv] Base repositioned -- run 'Calibrate Mobile Base' in the "
              "visualizer's Online RL Reset UI before the first episode (the episode reset "
              "will refuse to run until the calibration count advances).")
        self._remind_charger_replugged()

    def _reset_manual(self) -> None:
        """``place_config.RESET_DEFAULT.reset_mode == "manual"``: the ENTIRE
        reset -- contact-clearing, base+arm homing, everything -- is done by
        the operator's own hand (teleop) between episodes; nothing here talks
        to mmt_zebase at all. Unlike _reset_phase1()'s "human" mode (which only
        replaces the contact-clearing step -- reset_base_arm()'s automated
        homing still runs afterward), this replaces reset_base_arm() too.

        Use before phase1's heuristic lift or reset_base_arm's automated homing
        are trusted on real hardware, or whenever full manual control between
        episodes is wanted regardless of trust.
        """
        print(
            "\n" + "=" * 72 +
            "\n  RESET (manual): please reposition the arm/base/object by hand"
            "\n  (teleop) into a valid episode-start state now -- clear of contact,"
            "\n  base+arm homed. Nothing is automated this reset."
            "\n" + "=" * 72)
        while input("Ready to start next episode? type 'yes' to continue: "
                   ).strip().lower() != "yes":
            pass

    def _reset_phase1(self) -> None:
        """NOT CALLED AUTOMATICALLY ANY MORE -- kept for manual/debugging use
        only. Both per-episode arm_move_phases variants' first phase (a
        compliant +5cm back-off along the insertion axis, via mmt_zebase's own
        arm_move_phases mechanism) now does this same job server-side, so
        _reset_robot()'s "auto" mode no longer calls this method -- see that
        method's docstring.

        Get the gripper/object CLEAR of contact with the environment BEFORE
        reset_base_arm()'s automated home motion runs -- an insertion episode
        can end mid-contact (still seated in the jig, or against it), and that
        automated motion is a fixed, planner-driven trajectory that does NOT
        know to back off along the insertion axis first, so running it directly
        against live contact risks a large interaction force. Two modes
        (``place_config.RESET_DEFAULT.phase1_mode`` -- a PLACE-ONLY design, so
        it's tuned in place_config.py directly, same convention as the reward
        tuning in PlaceRewardConfig, rather than a constructor kwarg or CLI flag):

          "human"     -- blocks on an operator confirmation each episode: the
                         expert teleops the arm clear of contact by hand, then
                         confirms here. Safe default; requires supervision every
                         episode (no unattended training under this mode).
          "heuristic" -- lifts straight up (+Z, chassis frame) via
                         :meth:`move_compliant_twist` -- the SAME send_command/
                         compliance path a policy action takes (see that
                         method's docstring for why this was chosen over
                         :meth:`move_by_offset`'s motion-planner path, which is
                         collision-aware but NOT compliant), so it yields
                         instead of fighting resistance if contact isn't
                         actually clear yet. Stops on
                         RESET_DEFAULT.phase1_lift_distance (m) or
                         RESET_DEFAULT.phase1_max_duration (s), whichever first
                         -- PLACEHOLDER values, not yet tuned on real hardware.
                         Unattended (no operator confirmation needed).
        """
        reset_cfg = place_config.RESET_DEFAULT
        if reset_cfg.phase1_mode == "human":
            print(
                "\n" + "=" * 72 +
                "\n  RESET PHASE 1 (human): please teleop the gripper/object clear of"
                "\n  contact with the environment now -- the automated home motion that"
                "\n  follows does not know to back off contact first."
                "\n" + "=" * 72)
            while input("Clear of contact? type 'yes' to continue: "
                       ).strip().lower() != "yes":
                pass
        else:   # "heuristic" -- PlaceResetConfig.__post_init__ already validated this
            self.move_compliant_twist(
                [0.0, 0.0, reset_cfg.phase1_lift_speed, 0.0, 0.0, 0.0],
                max_duration=reset_cfg.phase1_max_duration,
                stop_position_delta=reset_cfg.phase1_lift_distance)

    # reset()/step() copied verbatim from MmtOnlineRlEnv (see its class docstring --
    # both raise NotImplementedError there now; every task names its own explicitly).
    # The ONLY change from the base's version: super().reset(seed=seed) ->
    # self._gym_reset_seed(seed) (see that method's docstring for why).
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Return (obs, info) for a new episode.

        On hardware (``not fake_env``) this homes the arm to a repeatable posture
        (keeping the object grasped, see :meth:`_reset_robot`) and settles BEFORE
        the first read.

        ``options={"target_bias": (x, y, z, roll, pitch, yaw)}`` replays that
        EXACT randomized-reset bias instead of sampling a fresh one (see
        ``_reset_robot``'s own docstring) -- ``None``/no ``options`` keeps
        today's normal random-sample behavior. Either way, the bias actually
        used this reset is returned in ``info["target_bias"]`` (``None`` in
        fake_env mode, or under ``reset_mode == "manual"``), so a caller can
        capture one reset's randomly-sampled bias and pass it back in as the
        override on a later reset"""
        self._gym_reset_seed(seed)
        self._t = 0
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        self._prev_quat = None   # first assemble_state() this episode has no prior sign to match
        self._prev_target_pose = None   # ... and no previous pose for the velocity feature
        self._start_target_pose = None   # ... and the start pose of the relative pose block is taken at the first assemble_state()
        self._obs_window.clear()   # next assemble_state() pads by repeating the first tick
        if self._expert_control:
            logging.info("Safety latch cleared on reset — policy resumes next episode.")
        self._expert_control = False   # clear the safety latch for the new episode
        target_bias = None
        if not self.fake_env:
            target_bias = self._reset_robot(
                target_bias_override=(options or {}).get("target_bias"))

        # Poll the status FIRST (sets self._status, the raw reward input), but do NOT
        # build the flat state yet -- reward_fn.reset() must update from this fresh
        # status BEFORE state assembly, since assemble_state reads env.object_position,
        # set during _reset_robot()'s object-pose hook (if enabled), which already ran
        # above. NOTE: unlike the base class, this does NOT also refresh
        # reset_ee_orientation/reset_ee_position here -- those were captured once, in
        # __init__, from the robot's pose BEFORE any reset ever ran, and _within_
        # state_range()'s box stays centered there for the whole run (see __init__).
        structured = self._poll_status()

        if not self.fake_env:
            if self.cfg.workspace_half_extent is not None:
                self._set_relative_workspace()   # box = current EE xyz ± half_extent
        if self.reward_fn is not None and self._status is not None:
            self.reward_fn.reset(self._status)   # captures reward baseline post-settle

        flat = self.observation_space.sample() if self.fake_env else {
            "state": self._assemble_state(structured)}
        return flat, {"target_bias": target_bias}

    def _within_state_range(self, twist: np.ndarray) -> bool:
        """True iff (a) the EE position PREDICTED after this step (current pos +
        linear twist * dt) stays within the ±STATE_RANGE box centered on the
        EEF-TARGET FRAME'S OWN ORIGIN (position [0,0,0], identity orientation)
        -- not a captured reading, a fixed constant: DEMONSTRATED_CHASSIS_T_
        EEF_TARGET IS the reference point by construction, so there is nothing
        to capture or initialize here -- AND (b) the CURRENT EE orientation has
        rotated no more than ±ORIENTATION_RANGE per axis from that same
        (identity) reference orientation, via proper SO(3) composition (never
        elementwise Euler subtraction -- see assemble_state's docstring for why
        that's unsafe: the same gimbal-lock/wrap-around failure modes apply
        here).

        Both current and predicted chassis-frame poses are re-expressed in
        EEF-TARGET frame via _eef_target_T_chassis() (same composition
        assemble_state uses) before comparing against the origin -- composing a
        fixed pose through a fixed transform preserves distances, so
        STATE_RANGE/ORIENTATION_RANGE mean the same physical excursion tolerance
        regardless of which frame the comparison happens in.

        Gated directly on mobile_base_calibration_valid (fails safe, returns
        False, if it isn't true yet) -- _eef_target_T_chassis() genuinely IS a
        live, calibration-dependent computation, and treating an invalid/
        identity one as if it were a real eef-target-frame pose would be
        actively misleading, not just unavailable. Should be unreachable in
        the real gym loop (reset() hard-fails a requested-but-unconfirmed
        calibration before step() can ever run), but this is not something to
        silently pass through as "in range" if it ever is reached anyway.

        Deliberately independent of the base class's reset_ee_position/
        reset_ee_orientation (chassis frame, construction-time) -- those stay
        untouched and serve a different purpose: reset_ee_orientation is ALSO
        read by _roll_pitch_hold_velocity() for the tilt-hold ACTION, which
        genuinely needs a chassis-frame reference.

        Orientation checks the CURRENT (already measured) pose rather than a
        one-step-ahead prediction like position does: rotation rates are slow
        enough relative to the 5 Hz control period that a one-tick-late trip is
        an acceptable safety margin, and it avoids having to pin down whether the
        twist's angular part composes on the left or right (world- vs.
        body-frame angular velocity) for a predictive version.

        A per-step safety bound, independent of assemble_state (whose output is
        the raw/absolute gripper-tip pose, not clipped to any box -- see its
        docstring). Deliberately separate from MmtOnlineRlEnv._is_safe() (force +
        expert takeover -- its workspace half is disabled for place, see
        workspace_lo/hi=None in __init__): out-of-range here just zeroes THIS
        step's twist (see step()), no latch, no expert control, policy resumes
        next step.

        Every exit point routes through _log_state_range_transition() so a
        persistent "policy never seems to move the robot" symptom is
        diagnosable from the actor's own terminal/log, without needing the
        pose/action viewer running -- see that method's docstring for why it
        prints on transitions (+ periodically while stuck out of range)
        rather than every 5 Hz tick."""
        status = self._status or {}
        eef_target_T_chassis = _eef_target_T_chassis(status)
        if eef_target_T_chassis is None:
            self._log_state_range_transition(
                False, "mobile_base_calibration_valid is False")
            return False

        from scipy.spatial.transform import Rotation

        v = np.asarray(twist, np.float32)[:3]
        chassis_T_gripper_tip = self.current_ee_pose()
        predicted_chassis_T_gripper_tip = chassis_T_gripper_tip.copy()
        predicted_chassis_T_gripper_tip[:3] += v * self.control_period
        predicted_eef_target_pose = _compose_rpy_poses(
            eef_target_T_chassis, predicted_chassis_T_gripper_tip)
        predicted_position = predicted_eef_target_pose[:3]
        if not (np.all(predicted_position >= STATE_RANGE_LO) and np.all(predicted_position <= STATE_RANGE_HI)):
            self._log_state_range_transition(
                False,
                f"predicted position {format_floats(predicted_position)} m "
                f"(eef-target frame) is outside the box lo={format_floats(STATE_RANGE_LO)} hi={format_floats(STATE_RANGE_HI)} m")
            return False

        current_eef_target_pose = _compose_rpy_poses(
            eef_target_T_chassis, chassis_T_gripper_tip)
        rel_rotvec = Rotation.from_euler(
            "xyz", current_eef_target_pose[3:6]).as_rotvec()
        in_range = bool(np.all(np.abs(rel_rotvec) <= ORIENTATION_RANGE))
        if not in_range:
            self._log_state_range_transition(
                False,
                f"orientation deviation {format_floats(np.degrees(rel_rotvec))} deg "
                f"(eef-target frame) exceeds +/-{np.degrees(ORIENTATION_RANGE):.1f} deg")
        else:
            self._log_state_range_transition(True, "")
        return in_range

    def _log_state_range_transition(self, in_range: bool, reason: str) -> None:
        """Prints on a True<->False transition of _within_state_range()'s
        result, plus every 100th consecutive tick while it STAYS out of
        range (a plain edge-trigger alone would print once at the start of a
        long stuck spell and then go silent, easy to miss if you weren't
        watching right at that moment -- the periodic reminder makes it
        visible from anywhere in the actor's log). Never prints on repeated
        in-range ticks -- the common case during normal operation."""
        if in_range:
            if not self._last_state_in_range:
                print(f"[PlaceSmallEnv] state back IN range after "
                      f"{self._state_out_of_range_streak} consecutive "
                      "out-of-range step(s).")
            self._state_out_of_range_streak = 0
        else:
            self._state_out_of_range_streak += 1
            if (self._state_out_of_range_streak == 1
                    or self._state_out_of_range_streak % 100 == 0):
                print(f"[PlaceSmallEnv] state OUT OF RANGE "
                      f"(streak={self._state_out_of_range_streak}) -- {reason} "
                      "-- twist zeroed this step (see _within_state_range()).")
        self._last_state_in_range = in_range

    def _exceeds_force_torque_limits(self, status: dict) -> bool:
        """True iff any per-axis |force|/|torque| component exceeds MAX_FORCE_N /
        MAX_TORQUE_NM: the MAX absolute value over the 200 Hz wrench_buffer samples
        since the last read (catches a brief spike a single end-of-step sample would
        miss), falling back to the single latest sample when no buffer is exposed for
        this arm. Sets self._safety_reason (shared with _is_safe()) on trip.

        Raw SENSOR frame throughout (the buffer is only ever exposed in that frame --
        see ft_feature's docstring), deliberately using the "wrench" key (not
        "wrench_at_gripper_tip_in_chassis") for the single-sample fallback too, so both
        paths check the same physical axes. Unlike a combined ||F||/||T|| norm, a
        per-axis check is NOT frame-invariant -- mixing frames between the two paths
        would silently change what each axis limit means.
        """
        buf = status.get(f"{self.arm}_arm_wrench_buffer")
        if buf is not None:
            b = np.asarray(buf, np.float32).reshape(-1, 6)
            if b.shape[0] == 0:
                return False
            extremes = np.abs(b).max(axis=0)
        else:
            arr = status.get("wrench")   # raw sensor-frame single sample, (2,6)
            if arr is None:
                return False
            w = np.asarray(arr, np.float32).reshape(-1, 6)
            row = w[0 if self.arm == "left" else 1] if w.shape[0] == 2 else w[-1]
            extremes = np.abs(row)

        if np.any(extremes[:3] > MAX_FORCE_N) or np.any(extremes[3:] > MAX_TORQUE_NM):
            self._safety_reason = (
                f"force/torque: [Fx,Fy,Fz,Tx,Ty,Tz]={format_floats(extremes)} "
                f"exceeds {MAX_FORCE_N}N / {MAX_TORQUE_NM}N*m per-axis limit")
            return True
        return False

    def current_ee_pose_eef_target_frame(self) -> np.ndarray | None:
        """Current gripper-tip pose (``[x,y,z,roll,pitch,yaw]``), expressed in
        the EEF-TARGET frame (``eef_target_T_gripper_tip = eef_target_T_chassis
        * chassis_T_gripper_tip`` -- see module docstring / ``assemble_state``'s
        own docstring for what that frame is and why: origin at
        ``DEMONSTRATED_CHASSIS_T_EEF_TARGET``, the recorded successful-
        insertion/"jig" pose, corrected for the live mobile-base-calibration
        offset -- i.e. this is "pose relative to the jig/target", invariant to
        base-docking error across resets/runs, unlike the raw chassis-frame
        pose from :meth:`current_ee_pose`).

        Returns ``None`` if no status is available yet (fake_env, or before
        the first reading) or ``mobile_base_calibration_valid`` is false (see
        :func:`_eef_target_T_chassis`) -- UNLIKE
        :meth:`_maybe_publish_pose_action_frame`'s own diagnostics-only
        fallback to the raw chassis-frame pose, callers here get an explicit
        ``None`` rather than a silently-wrong pose, since this is meant for
        offline analysis (e.g. iterated resets),
        not a live viewer that would rather show something than nothing."""
        if self._status is None:
            return None
        eef_target_T_chassis = _eef_target_T_chassis(self._status)
        if eef_target_T_chassis is None:
            return None
        return _compose_rpy_poses(eef_target_T_chassis, self.current_ee_pose())

    def _maybe_publish_pose_action_frame(self, twist: np.ndarray, state_in_range: bool) -> None:
        """If pose/action viz is enabled, publish this tick's eef-target-frame EE
        pose + the twist actually sent (post safety-zeroing) + latch/validity
        flags to a SEPARATE viewer process (tests/pose_action_viewer_while_
        learning.py) -- see POSE_ACTION_VIZ_ADDRESS's docstring for why this
        reuses reward_ipc's Publisher/Subscriber directly. Same non-blocking,
        never-raising, drop-stale-frame guarantees as _maybe_publish_render_frame
        -- a viz problem must never affect the control loop.

        Uses self.current_ee_pose() (not env.pose_feature(structured)) since no
        ``structured`` dict is available in step() -- both read the same
        chassis_T_<arm>_gripper_tip status row, just via a different accessor.
        No-op if disabled or no status is available yet (fake_env, or no
        reading this tick). eef_target_T_gripper_tip falls back to the raw
        chassis-frame pose (identity eef_target_T_chassis) when
        mobile_base_calibration_valid is false -- unlike assemble_state()/
        _within_state_range(), this is diagnostics-only, and the payload
        already carries mobile_base_calibration_valid for the viewer to flag,
        so silently drawing a fallback here (rather than dropping the frame
        entirely) keeps the viewer showing SOMETHING while waiting for a
        calibration to land."""
        if self._pose_action_viz_publisher is None or self._status is None:
            return
        # Diagnostics-only fallback: an identity eef_target_T_chassis composes
        # to exactly the raw chassis-frame pose (see current_ee_pose_eef_
        # target_frame's docstring on why THAT method returns None instead).
        eef_target_T_gripper_tip = self.current_ee_pose_eef_target_frame()
        if eef_target_T_gripper_tip is None:
            eef_target_T_gripper_tip = self.current_ee_pose()
        self._pose_action_viz_publisher.publish({
            "timestamp": self._status.get("timestamp", 0),
            "eef_target_T_gripper_tip": eef_target_T_gripper_tip,   # [x,y,z,roll,pitch,yaw]
            "twist_sent": np.asarray(twist, np.float32),             # chassis frame
            "action_mode": self.action_config.mode,
            "state_in_range": bool(state_in_range),
            "expert_control": bool(self._expert_control),
            "mobile_base_calibration_valid":
                bool(self._status.get("mobile_base_calibration_valid", False)),
        })

    def step(self, action: np.ndarray):
        """Apply one normalized action; return (obs, reward, terminated, truncated, info)."""
        step_start = time.time()
        action = np.asarray(action, dtype=np.float32)

        twist = self._augment_twist(self._action_fn(self, action))

        # Safety latch (harder check): MmtOnlineRlEnv._is_safe()'s force check
        # (cfg.max_force_n; its workspace half is disabled for place -- see
        # workspace_lo/hi=None in __init__) or a per-axis force/torque spike
        # (MAX_FORCE_N / MAX_TORQUE_NM, MAX over the wrench_buffer since the last
        # read -- see _exceeds_force_torque_limits()) STOPS the policy for the
        # rest of the episode; only the expert can move the arm from here.
        # Distinct from _within_state_range() below: this does not clear until
        # reset() (or an explicit cfg.resume_signal_path touch).
        if not self.fake_env:
            if not self._expert_control:
                if not self._is_safe(twist, self._status) or (
                        self._status is not None
                        and self._exceeds_force_torque_limits(self._status)):
                    self._enter_expert_control()
            elif self.cfg.resume_signal_path:
                self._maybe_resume_from_expert()

        # Captured (not just tested inline) so info can report it below without
        # calling _within_state_range() a second time or changing what it does.
        state_in_range = True
        if self._expert_control:
            twist = _hold_twist()
        elif not self.fake_env:
            state_in_range = self._within_state_range(twist)
            if not state_in_range:
                twist = _hold_twist()   # would leave the ±STATE_RANGE box -> hold this step
        command = self._twist_to_command(twist)
        if not self.fake_env:
            self._send_action(command, self._obs_timestamp, self.tcp)
        self._sleep_to_control_rate(step_start)

        flat = self._read_observation()
        self._maybe_publish_pose_action_frame(twist, state_in_range)

        reward = self.reward(self._status, command)
        terminated = self._compute_terminated(self._status)
        self._t += 1
        truncated = self._t >= self.cfg.max_traj_length

        info: dict = {}
        # Safety-latch state: tells the actor the policy is stopped (expert owns the
        # episode). A pure hold (latched, no expert action) is not a policy transition
        # -- see transition_routing.classify_transition(), which routes this to "skip".
        if self._expert_control:
            info["expert_control"] = True
            if self._safety_reason is not None:
                info["safety_reason"] = self._safety_reason
        # Soft, non-latching trip (see _within_state_range) -- this step's twist was
        # zeroed but the policy resumes next step, unlike expert_control above. Surfaced
        # separately since it's a different (and today easy-to-miss) condition from the hard latch.
        if not state_in_range:
            info["state_range_triggered"] = True
        # Server-side intervention: teleop is arbitrated by the ZZK server. When the
        # status flags policy_interrupted, recover the human's action from the status's
        # executed_parts_reference_motions teleop-sourced samples (via normalize_action,
        # normalized to the policy's [-1,1]) and surface it as info["intervene_action"],
        # so the actor overrides the stored action and routes this transition to the
        # demo buffer.
        if (self._intervene_fn is not None and self._status is not None
                and self._status.get("policy_interrupted")):
            a = self._intervene_fn(self, self._status)
            if a is not None:
                info["intervene_action"] = np.asarray(a, dtype=np.float32)
        return flat, reward, terminated, truncated, info
