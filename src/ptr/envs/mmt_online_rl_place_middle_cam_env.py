#!/usr/bin/env python3
"""PlaceMiddleCamEnv — MmtOnlineRlEnv for the placing task of the MIDDLE object on tzkmc0003.

Sed copy of mmt_online_rl_place_large_cam_env.py (2026-11-16) reading config/place_middle_cam_config.py instead, made so
tests/task_gain_eval.py can drive step() on the middle object. Reset values (posture, demonstration, state range) are the
middle config's existing ones and have NOT been re-captured on tzkmc0003, so reset() is untested here; the gain test never calls it.
Original header follows (it describes the large object).


Copy of mmt_online_rl_place_large_env.py (tzkm0004) reading config/place_middle_cam_config.py, with a
different per-episode ARM-ONLY reset: a 4-stage sequence (see RESET_ARM_MOVE_PHASES) that assumes
the mobile-base calibration is ALREADY valid (done once, from the visualizer UI or after
reset_base_to_start()) and never recalibrates -- _reset_robot() refuses to run otherwise.

Mirrors PickEnv's structure (envs/mmt_online_rl_pick_env.py) 1:1 -- self-contained
env config + reward + state/action assembly, safety checks (state-range zero-out,
force/torque latch), and an F/T tare gate at construction -- so the two tasks stay
structurally consistent. The reward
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
import functools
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
from gymnasium.spaces import Box, Dict as DictSpace

from src.ptr.config import place_middle_cam_config as place_config
from src.ptr.config.robot_config import (
    TELEOP_MAX_ROTATION_VELOCITY, TELEOP_MAX_TRANSLATION_VELOCITY, TELEOP_MAX_VELOCITY_FRACTION,
)
from src.ptr.envs.mmt_online_rl_env import (
    ArmMovePhase, MmtEnvConfig, MmtOnlineRlEnv, STATE_POSE_ROWS, ZZK_STATE_COLS,
    ZZK_STATE_ROWS, format_floats, _compose_rpy_poses, _invert_rpy_pose,
)
from src.ptr.rewards.base import SuccessReward
from src.ptr.rewards import reward_ipc as _reward_ipc
from src.ptr.rewards.place.contact_state_tcn import (
    CONTACT_EMBED_DIM, N_WRENCH_AXES, TWIST_DIM, WRENCH_EMBED_DIM,
    WRENCH_HIDDEN_CHANNELS, WRENCH_KERNEL_SIZE, WRENCH_POOL,
    WRENCH_SAMPLES_PER_STEP, OBS_WINDOW_LEN, _tcn_config_for_window,
)
from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier
from src.ptr.rewards.place.jax_poolers import make_pooler
from src.ptr.rewards.place.place_success_classifier_state import PlaceSuccessClassifier
from src.ptr.rewards.utils import wrench_sensor_to_gripper_tip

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
# latch is disabled -- see workspace_lo/hi=None in PlaceMiddleCamEnv.__init__'s
# MmtEnvConfig).
STATE_RANGE = 0.05

# Per-axis position box (meters) of the twist-safety check in _within_state_range(), in
# the EEF-TARGET frame (lo <= p <= hi): from config/place_middle_cam_config.py::
# STATE_RANGE_DEFAULT (single source of truth, also read by the live viewers; see there
# for the values and the frame-conversion rationale). THE single position safety bound
# for place_large -- STATE_RANGE above is now only the normalization scale of the
# (opt-in) PlaceDistanceShapedReward.
STATE_RANGE_LO = np.array(place_config.STATE_RANGE_DEFAULT.position_lo, np.float64)
STATE_RANGE_HI = np.array(place_config.STATE_RANGE_DEFAULT.position_hi, np.float64)

# Max allowed rotation (radians, per axis of the relative rotation vector) away
# from the construction-time EE orientation -- see _within_state_range(). Unlike
# STATE_RANGE, this has no PickEnv equivalent (pick doesn't bound orientation);
# place needs it because insertion motion can meaningfully reorient the tool.
# 0.15*pi (~30deg) is a orientation margin, comfortably short of a half turn.
ORIENTATION_RANGE = place_config.STATE_RANGE_DEFAULT.orientation_range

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


def _apply_out_of_range_reward(reward: float, terminated: bool, state_in_range: bool) -> float:
    """Reward of one step: PlaceStateRangeConfig.out_of_range_reward (-0.1) when this step's twist would have left the
    state-range box (the step was held), except on a terminating (success) step, which keeps its own reward."""
    if not state_in_range and not terminated:
        return float(place_config.STATE_RANGE_DEFAULT.out_of_range_reward)
    return reward


def _in_alignment_band(eef_target_pose: np.ndarray) -> bool:
    """True iff a gripper-tip pose ``[x, y, z, rx, ry, rz]`` already composed into the EEF-TARGET (jig) frame is within the pose-estimation error of the jig target SIDEWAYS and in YAW:
    |x|, |y| <= AlignmentBandConfig.position_xy and |yaw| <= AlignmentBandConfig.yaw. z (the insertion direction) and roll/pitch are not checked here. yaw = ``pose[5]`` wrapped to
    [-pi, pi], the same yaw the policy's pose feature uses (_yaw_sin_cos)."""
    band = place_config.ALIGNMENT_BAND_DEFAULT
    pose = np.asarray(eef_target_pose, np.float64)
    yaw = (pose[5] + np.pi) % (2.0 * np.pi) - np.pi
    return bool(abs(pose[0]) <= band.position_xy and abs(pose[1]) <= band.position_xy and abs(yaw) <= band.yaw)


def _apply_alignment_bonus(reward: float, terminated: bool, state_in_range: bool, in_alignment_band: bool) -> float:
    """Adds the small positive AlignmentBandConfig.reward to a step that is NOT a success (terminated) step and was NOT held for leaving the state-range box (those keep their reward: 1.0 / -0.1),
    when the pose after the step is in the alignment band. ``max`` so a bigger reward (e.g. a dense reward mode) is never lowered: the bonus is a floor, not an addition."""
    if terminated or not state_in_range or not in_alignment_band:
        return reward
    return float(max(reward, place_config.ALIGNMENT_BAND_DEFAULT.reward))


def _progress_reward(phi_prev: float | None, phi: float | None, terminated: bool, state_in_range: bool) -> float:
    """Potential-based progress term ``scale * (gamma * phi(s') - phi(s))`` (ProgressRewardConfig); phi(s') = 1 on the success step. 0 when there is no previous or current potential (first step after
    reset, no reward input yet), when the step was held for leaving the state box, or when scale is 0."""
    cfg = place_config.PROGRESS_REWARD_DEFAULT
    if cfg.scale <= 0.0 or phi_prev is None or phi is None or not state_in_range:
        return 0.0
    phi_next = 1.0 if terminated else phi
    return float(cfg.scale * (cfg.gamma * phi_next - phi_prev))


class FirstHoleBonus:
    """Pays FirstHoleRewardConfig.reward once per episode, the first step at which any single hole's score has been >= threshold for ``window`` consecutive steps (one history per hole). ``update``
    takes the per-hole scores of one step and returns this step's bonus (0.0 on every other step)."""

    def __init__(self, cfg: "place_config.FirstHoleRewardConfig", n_holes: int):
        self.cfg = cfg
        self._hist = [deque(maxlen=cfg.window) for _ in range(n_holes)]
        self._paid = False

    def reset(self) -> None:
        for h in self._hist:
            h.clear()
        self._paid = False

    def update(self, probs) -> float:
        for h, p in zip(self._hist, probs):
            h.append(float(p))
        if self._paid or self.cfg.reward <= 0.0:
            return 0.0
        if any(len(h) == self.cfg.window and all(p >= self.cfg.threshold for p in h) for h in self._hist):
            self._paid = True
            return float(self.cfg.reward)
        return 0.0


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
# Height (px) the camera frames are shrunk to before they go to the live reward viewer.
_RENDER_PANEL_HEIGHT = 300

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
# This task's own fraction (place_config.TELEOP_VELOCITY_FRACTION = 0.1), not the shared 0.2 default.
_SPEED_SCALE = place_config.TELEOP_VELOCITY_FRACTION / TELEOP_MAX_VELOCITY_FRACTION
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY * _SPEED_SCALE   # 0.125 * 0.2 = 0.025 m/s
# Fixed chassis-frame Z velocity (m/s) for 3D mode. Negative Z is downward for
# the place setup (the reset contact-clearing move uses positive Z to lift).
# Read from place_config so the task's action settings have one source of truth.
FIXED_DOWNWARD_SPEED = place_config.ACTION_DEFAULT.fixed_downward_speed
# Maximal yaw rate (rad/s) the normalized [-1,1] yaw action maps to -- same
# source/reasoning as MAX_SPEED.
MAX_ANGULAR_SPEED = TELEOP_MAX_ROTATION_VELOCITY * _SPEED_SCALE   # 0.2 * 0.2 = 0.04 rad/s

# Per-mode policy contracts. These tables are shared by denormalize_action,
# normalize_action, and PlaceMiddleCamEnv's Gym action-space construction so dimensions,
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
# its checkpoint). Fixed at 5 via a grouped-LOEO + train_final sweep over
# 5/10/15/20: no real accuracy gain from a longer window (differences were
# within fold-to-fold noise), so kept at the simplest option.

# --- Reset frames/object/demonstration -- see PlaceMiddleCamEnv.reset_base_to_start()
#     (ONE-TIME base positioning) and _reset_robot() (per-episode, arm-only). ---
# Two-stage one-time base positioning, identical to ReachPoseEnv's per-episode
# version (see mmt_online_rl_reach_pose_env.py::ReachPoseEnv._reset_robot(),
# this task's curriculum predecessor) -- duplicated here rather than shared
# (see that module's docstring on being copied rather than sharing code).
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
# so its own voxels aren't treated as an obstacle by the "planned" phase below.
# Value is place_small_config.py::PlaceResetConfig's source of truth.
GRASPED_OBJECT_NAME = place_config.RESET_DEFAULT.grasped_object_name

# Demonstration file (under task_assets_path/demonstrations_yan) for the
# "demonstration" phase below -- see MmtOnlineRlEnv.reset_base_arm()'s
# arm_move_phases mechanism. Value is
# place_small_config.py::PlaceResetConfig's source of truth.
DEMONSTRATION_NAME = place_config.RESET_DEFAULT.demonstration_name

# Per-episode arm-only reset sequence -- see MmtOnlineRlEnv.reset_base_arm()'s arm_move_phases
# mechanism.
# RESET_ARM_MOVE_PHASES -- the per-episode arm-only reset (mmt_zebase's PtrTaskOnlineRl). Two
# stages, ALWAYS the same (no calibrating variant: the mobile-base calibration must already be
# valid, see _require_valid_calibration()). 2026-11-18: place_middle_cam has its OWN reset; the
# four-stage reset (back off 0.15 m, planned move to the posture, hover demonstration, descend
# 0.13 m) belongs to place_large_cam, whose demonstration file is a hover pose 15 cm above the jig.
#   1. "manual_relative" -- back off from contact, a compliant +reset_cfg.backoff_distance (0.08 m,
#      chassis +Z) via mmt_zebase's HybridCartesianController.
#   2. "demonstration" -- Cartesian move to DEMONSTRATION_NAME's recorded place_target arm-tip pose
#      (the pre-contact pose), corrected by the calibrated chassis delta (Δ, server-side) plus
#      target_bias (see _sample_target_bias(): random x/y/yaw around the center in
#      PlaceResetConfig). This is the episode start pose; there is no planned move and no descent.
RESET_ARM_MOVE_PHASES = (
    ArmMovePhase(type="manual_relative", axis="z", positive_direction=True,
                 distance_meters=place_config.RESET_DEFAULT.backoff_distance),
    ArmMovePhase(type="demonstration"),
)


def _arm_move_phases_for_reset(
        target_bias: tuple[float, ...] = (0.0,) * 6,
        perform_mobile_base_calibration: bool = False,
) -> tuple[ArmMovePhase, ...]:
    """RESET_ARM_MOVE_PHASES with target_bias set on its "demonstration" phase (the default, all
    zeros, leaves that phase at ArmMovePhase's own no-bias default). Requests mobile-base
    calibration on that phase only when ``perform_mobile_base_calibration`` is True (2026-11-25: the
    PTR_CALIBRATE_EVERY_EPISODE=1 option, see _reset_robot()); the default never calibrates. Returns a
    fresh tuple (via dataclasses.replace) rather than mutating the shared module-level ArmMovePhase
    instances."""
    return tuple(
        dataclasses.replace(phase, target_bias=target_bias, perform_mobile_base_calibration=perform_mobile_base_calibration)
        if phase.type == "demonstration" else phase
        for phase in RESET_ARM_MOVE_PHASES)

# Read from place_config so this stays in sync with offline tools (e.g.
# generate_reward_replay_video.py) that simulate the training loop's
# episode/reset segmentation over a recorded demo -- see
# PlaceResetConfig.episode_reset_wait_seconds/_with_calibration's docstrings
# in config/place_config.py for the full rationale/tuning notes.
EPISODE_RESET_WAIT_SECONDS = place_config.RESET_DEFAULT.episode_reset_wait_seconds
# Longer wait for a reset that also calibrates the mobile base (head sweep + localization), as in place_middle (PlaceResetConfig).
EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION = place_config.RESET_DEFAULT.episode_reset_wait_seconds_with_calibration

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

# Which modalities the policy/critic see, see place_config.PolicyInputConfig.
POLICY_INPUT = place_config.POLICY_INPUT_DEFAULT
# Per-tick vision feature in the state: the reward model's frozen ResNet features of all cameras,
# concatenated (raw, no compression).
VISION_TICK_DIM = POLICY_INPUT.n_cameras * POLICY_INPUT.camera_feat_dim

# Token mode (use_vision and pool in attention | fixed_map): the observation also holds the window of ResNet token grids of each hole's camera (keys vision_A / vision_B, float16, (vision_window, N, token_dim)),
# a pooler INSIDE the agent turns them into the per-camera vectors and is trained; the flat state then has no vision block. Needs TokenReplayBuffer (training/token_replay_buffer.py).
TOKEN_MODE = POLICY_INPUT.use_vision and POLICY_INPUT.pool in ("attention", "fixed_map")
TOKEN_KEYS = ("vision_A", "vision_B")


def normalize_pose_block(pose, mode: str):
    """The pose block of the state (last axis = _POSE_FEAT_DIMS[mode]) scaled so the state-range box wall is about +-1: x, y, z -> (v - centre) / half-width of place_config.STATE_RANGE_DEFAULT; the yaw
    pair [sin, cos] -> [sin / sin(wall), (cos - 1) / (1 - cos(wall))] with wall = the box's orientation range (6D: only x, y, z are scaled, the quaternion is left alone). Same shape. Raw meters would be
    +-0.05 at the wall, tiny next to the z-scored F/T and camera features (see PolicyInputConfig.pose_normalize)."""
    box = place_config.STATE_RANGE_DEFAULT
    lo, hi = np.asarray(box.position_lo, np.float32), np.asarray(box.position_hi, np.float32)
    centre, half = (hi + lo) / 2.0, (hi - lo) / 2.0
    wall = box.orientation_range
    n_pos = {"3D": 2, "4D": 3, "6D": 3}[mode]
    pos = (pose[..., :n_pos] - centre[:n_pos]) / half[:n_pos]
    if mode == "6D":
        return jnp.concatenate([pos, pose[..., n_pos:]], axis=-1)
    sin, cos = pose[..., n_pos:n_pos + 1], pose[..., n_pos + 1:n_pos + 2]
    return jnp.concatenate([pos, sin / np.sin(wall), (cos - 1.0) / (1.0 - np.cos(wall))], axis=-1)


@functools.partial(jax.jit, static_argnames=("pose_lo", "pose_hi", "mode", "sigma_xy", "sigma_yaw"))
def _offset_poses(state, next_state, key, *, pose_lo: int, pose_hi: int, mode: str, sigma_xy: float, sigma_yaw: float):
    """The pose block of ``state`` and ``next_state`` (..., D) with ONE random offset per row (x, y ~ N(0, sigma_xy) m, yaw ~ N(0, sigma_yaw) rad) added to both; the rest is untouched. 3D = [x, y, sin, cos],
    4D = [x, y, z, sin, cos]; the yaw pair is turned into the angle, shifted and turned back."""
    n_pos = {"3D": 2, "4D": 3}[mode]
    kx, ky, kyaw = jax.random.split(key, 3)
    shape = state.shape[:-1]
    eps = jnp.zeros(shape + (n_pos,), state.dtype)
    eps = eps.at[..., 0].set(sigma_xy * jax.random.normal(kx, shape)).at[..., 1].set(sigma_xy * jax.random.normal(ky, shape))
    eps_yaw = sigma_yaw * jax.random.normal(kyaw, shape)

    def shift(x):
        pose = x[..., pose_lo:pose_hi]
        yaw = jnp.arctan2(pose[..., n_pos], pose[..., n_pos + 1]) + eps_yaw
        new = jnp.concatenate([pose[..., :n_pos] + eps, jnp.sin(yaw)[..., None], jnp.cos(yaw)[..., None]], axis=-1)
        return x.at[..., pose_lo:pose_hi].set(new.astype(x.dtype))
    return shift(state), shift(next_state)


class PoseOffsetAugment:
    """The learner's batch hook (PlaceMiddleCamEnv.batch_augment_fn, read by training/mmt_online_rl.py::sample_rlpd): adds one random pose offset to each transition, the same on its state and next
    state (see place_config.PoseCalibrationNoiseConfig). A fresh draw every call."""

    def __init__(self, cfg, mode: str, seed: int = 0):
        if mode not in ("3D", "4D"):
            raise ValueError(f"pose offset augmentation supports the 3D and 4D action modes (pose = [x, y, (z,) sin, cos]), got {mode!r}")
        self.cfg, self.mode = cfg, mode
        self._key = jax.random.PRNGKey(seed)

    def __call__(self, batch):
        if not self.cfg.enabled:
            return batch
        self._key, key = jax.random.split(self._key)
        lo, hi = state_layout(self.mode)["pose"]
        state, next_state = _offset_poses(
            jnp.asarray(batch["observations"]["state"]), jnp.asarray(batch["next_observations"]["state"]), key, pose_lo=lo, pose_hi=hi, mode=self.mode,
            sigma_xy=float(self.cfg.sigma_xy), sigma_yaw=float(np.radians(self.cfg.sigma_yaw_deg)))
        return batch.copy({"observations": batch["observations"].copy({"state": state}),
                           "next_observations": batch["next_observations"].copy({"state": next_state})})


def state_layout(mode: str) -> dict[str, tuple[int, int]]:
    """``name -> (start, stop)`` of each block in the flat state, in order: ``contact`` (a
    fixed OBS_WINDOW_LEN-tick window of [twist, wrench], if use_ft), ``pose`` (current, always),
    ``vision`` (a vision_window-tick window of ResNet features, if use_vision). Plus ``"size"``.
    assemble_state() writes and PlaceStateEncoder reads the state with this one function."""
    blocks = []
    if POLICY_INPUT.use_ft:
        blocks.append(("contact", WINDOWED_TICK_DIM * OBS_WINDOW_LEN))
    blocks.append(("pose", _POSE_FEAT_DIMS[mode]))
    if POLICY_INPUT.use_vision and not TOKEN_MODE:
        blocks.append(("vision", VISION_TICK_DIM * POLICY_INPUT.vision_window))
    layout, start = {}, 0
    for name, size in blocks:
        layout[name] = (start, start + size)
        start += size
    layout["size"] = (0, start)
    return layout

# Per-axis contact force/torque safety limit (N / N*m) -- PLACEHOLDER values, copied
# from PickEnv, not yet derived from the ATI transducer's actual rated range or
# retuned for place's contact profile. Componentwise (|Fx|,|Fy|,|Fz| and
# |Tx|,|Ty|,|Tz| each independently), NOT a combined norm: trips on a large reading
# on a single axis even if the others are small. See
# PlaceMiddleCamEnv._exceeds_force_torque_limits().
MAX_FORCE_N = 30.0     # recorded place_large demos reach 22-30 N per axis at/near the
                       # labeled success contact, so going lower would trip the latch on a
                       # demo-like insertion.
MAX_TORQUE_NM = 6.0    # was 15.0 -- kept low because a large torque rotates the held
                       # object; recorded demos stay < 3 N*m, so this leaves ~2x margin.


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
            # should be unreachable under PlaceMiddleCamEnv's much tighter orientation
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
    :meth:`PlaceMiddleCamEnv.step` may replace the entire result with zero.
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
    current_ee_pose_eef_target_frame()'s own docstring."""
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
    jig_linear = np.array([-np.sign(x) * cfg.xy_speed, -np.sign(y) * cfg.xy_speed,
                           -np.sign(z) * cfg.z_speed])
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
    each episode in :meth:`PlaceMiddleCamEnv.reset`) -- so consecutive ticks in the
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


SEAT_CALIBRATION_MAX_OFFSET = 0.05   # m: a seated position farther than this from the configured target (the state box half-width) is refused as a mistake


def seat_calibration(delta: np.ndarray, current_chassis_T_tip: np.ndarray, target_cfg: np.ndarray) -> dict:
    """Seat calibration math (all full SE(3), see _compose_rpy_poses).

        s_meas = inverse(Δ) * chassis_T_tip      the seated tip pose in the Δ-corrected demonstrated-chassis frame
        e      = s_meas[:3] - target_cfg[:3]     error of the configured seat position (Δ error + grasp change)
        bias   = R(Δ) e                          the same offset as a CHASSIS-frame vector

    The reset hovers at Δ * (demonstrated pose) + bias_translation (the bias is pre-multiplied, chassis frame), so adding ``bias`` to the bias center moves the hover by exactly ``e``
    in the demonstrated-chassis frame (Δ (p + e) = Δ p + R(Δ) e). The EEF target position becomes s_meas[:3], so the pose the policy sees is relative to the physical seat. Orientation of the
    target is NOT changed (only reported): the tilt hold and the reset hover keep the configured tool axis.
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


def assemble_state(env, structured) -> np.ndarray:
    """Placing state = a fixed OBS_WINDOW_LEN-tick window of [twist, wrench]
    features (see _windowed_tick_features), oldest-first, flattened, PLUS the
    CURRENT (unwindowed) gripper-tip pose appended once -- see module
    docstring for why pose needs no history while [twist, wrench] does --
    PLUS a window of frozen ResNet camera features (_vision_window_feature).
    The contact and vision blocks are optional (POLICY_INPUT.use_ft/use_vision);
    state_layout() gives the exact block order and sizes.

    The pose is expressed in the EEF-TARGET frame (eef_target_T_gripper_tip =
    eef_target_T_chassis * chassis_T_gripper_tip, see _eef_target_T_chassis()
    and DEMONSTRATED_CHASSIS_T_EEF_TARGET's docstring), not the raw chassis
    frame and not the annotation-based jig_target_T_chassis (kept, still read
    from status elsewhere, but no longer used here -- real-world testing found
    manually placing the jig_target_name map annotation wasn't accurate enough
    for a usable success target). This makes the observation invariant to
    base-docking error across resets/runs, given a valid calibration;
    PlaceMiddleCamEnv._reset_robot() guarantees mobile_base_calibration_valid before an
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
    episode in :meth:`PlaceMiddleCamEnv.reset`; the FIRST tick after that pads the
    window by repeating itself ``OBS_WINDOW_LEN`` times (matching hil-serl's
    ``ChunkingWrapper`` convention), since there's no real history yet.
    """
    mode = env.action_config.mode
    parts = []
    if POLICY_INPUT.use_ft:
        feat = _windowed_tick_features(env, structured)
        if len(env._obs_window) == 0:
            env._obs_window.extend([feat] * env._obs_window.maxlen)
        else:
            env._obs_window.append(feat)
        parts.append(np.concatenate(list(env._obs_window)))

    chassis_T_gripper_tip = env.pose_feature(structured)   # [x,y,z,rx,ry,rz]
    eef_target_T_chassis = _eef_target_T_chassis(env._status or {})
    if eef_target_T_chassis is None:   # fake_env only -- see docstring above
        eef_target_T_chassis = np.zeros(6, np.float64)
    pose = _compose_rpy_poses(eef_target_T_chassis, chassis_T_gripper_tip)

    if mode == "6D":
        pose_feat = np.concatenate([pose[:3], _sign_continuous_quat(env, pose)])
    elif mode == "4D":
        pose_feat = np.concatenate([pose[:3], _yaw_sin_cos(pose)])
    else:  # "3D"
        pose_feat = np.concatenate([pose[:2], _yaw_sin_cos(pose)])
    parts.append(pose_feat)

    if POLICY_INPUT.use_vision and not TOKEN_MODE:
        parts.append(_vision_window_feature(env))
    return np.concatenate(parts).astype(np.float32)


def _vision_window_feature(env) -> np.ndarray:
    """The last ``vision_window`` ticks of the frozen ResNet features, oldest first, flattened:
    ``(vision_window * VISION_TICK_DIM,)``. The features come from the reward classifier's
    memoized encode_vision() (one ResNet pass per status, shared with the reward). Like the
    contact window, the first tick of an episode pads the window by repeating itself. A tick with
    no feature yet (a camera not seen) reuses the previous one, or zeros at the very start."""
    status = env._status
    feat = env._vision_source.encode_vision(status) if status is not None else None
    if feat is None:   # no feature yet (a camera not seen)
        feat = env._vision_window[-1] if env._vision_window else np.zeros(VISION_TICK_DIM, np.float32)
    feat = np.asarray(feat, np.float32)
    if len(env._vision_window) == 0:
        env._vision_window.extend([feat] * env._vision_window.maxlen)
    else:
        env._vision_window.append(feat)
    return np.concatenate(list(env._vision_window))


def _vision_token_obs(env) -> dict:
    """Token mode: ``{"vision_A": (vision_window, N_A, token_dim), "vision_B": ...}`` float16, the last ``vision_window`` ticks of each hole's ResNet layer3 tokens, oldest first. The tokens come from
    the reward classifier's memoized pass (one ResNet forward per status, shared with the reward). Like the other windows, the first tick of an episode pads the window by repeating itself, and a tick
    with no tokens yet (a camera not seen) reuses the previous one, or zeros at the very start."""
    status = env._status
    toks = env._vision_source.encode_tokens(status) if status is not None else None
    if toks is None:
        toks = env._last_tokens if env._last_tokens is not None else {
            h: np.zeros((gh * gw, POLICY_INPUT.token_dim), np.float16) for h, (gh, gw) in zip("AB", POLICY_INPUT.token_grids)}
    env._last_tokens = toks
    out = {}
    for key, h in zip(TOKEN_KEYS, "AB"):
        window, tick = env._token_window[h], np.asarray(toks[h], np.float16)
        if len(window) == 0:
            window.extend([tick] * window.maxlen)
        else:
            window.append(tick)
        out[key] = np.stack(list(window))
    return out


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
    contact_embed_dim: int = CONTACT_EMBED_DIM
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


class VisionEncoder(nn.Module):
    """Trainable head over the frozen ResNet camera features: per-camera
    LayerNorm + Dense + ReLU, then the same causal TemporalBlock stack as the contact-state TCN
    (_tcn_config_for_window), then a Dense to ``embed_dim``. The ResNet itself lives on the actor
    (torch) and is never trained; this head is the only trainable vision part, trained by the
    critic loss (the actor sees it through stop_gradient, like hil-serl's encoder).

    The per-camera layers do not share weights (the views differ). LayerNorm on the raw
    ResNet feature fixes its scale, so no fitted scaler is needed."""
    n_cameras: int
    camera_feat_dim: int
    camera_proj_dim: int
    embed_dim: int
    num_channels: tuple[int, ...]
    kernel_size: int
    dilation_base: int

    @nn.compact
    def __call__(self, vision):
        """vision: ``(*batch_shape, K, n_cameras * camera_feat_dim)`` -> ``(*batch_shape, embed_dim)``."""
        *batch_shape, k, _ = vision.shape
        flat = vision.reshape(-1, k, self.n_cameras, self.camera_feat_dim)   # (B', K, cams, F)
        per_cam = []
        for c in range(self.n_cameras):
            x = nn.LayerNorm(name=f"cam{c}_norm")(flat[:, :, c, :])
            per_cam.append(nn.relu(nn.Dense(self.camera_proj_dim, name=f"cam{c}_proj")(x)))
        x = jnp.concatenate(per_cam, axis=-1)                                # (B', K, cams*proj)
        x = nn.Conv(features=self.num_channels[0], kernel_size=(1,))(x)
        for i, ch in enumerate(self.num_channels):
            x = _FlaxCausalTemporalBlock(ch, self.kernel_size, self.dilation_base ** i)(x)
        out = nn.Dense(self.embed_dim)(x[:, -1, :])                          # causal: current tick
        return out.reshape(*batch_shape, self.embed_dim)


def make_vision_encoder() -> VisionEncoder:
    """The policy's VisionEncoder, built from POLICY_INPUT. The one place its size is decided, shared
    by PlaceStateEncoder and rewards/place/vision_encoder_pretrain.py, so pretrained weights fit."""
    vcfg = _tcn_config_for_window(POLICY_INPUT.vision_window)
    return VisionEncoder(
        n_cameras=POLICY_INPUT.n_cameras, camera_feat_dim=POLICY_INPUT.camera_feat_dim,
        camera_proj_dim=POLICY_INPUT.camera_proj_dim, embed_dim=POLICY_INPUT.vision_embed_dim,
        num_channels=tuple(vcfg["num_channels"]), kernel_size=vcfg["kernel_size"],
        dilation_base=vcfg["dilation_base"], name="vision")


class JointEncoder(nn.Module):
    """F/T and camera features in ONE causal TCN (POLICY_INPUT.joint). Per tick the input is
    ``[twist (6) + raw wrench (40 x 6), both z-scored with the joint encoder's own scaler.pkl, then
    camera A (512), camera B (512)]``; the twist and the wrench window go through the same WrenchEncoder
    as the contact TCN, each camera through its own LayerNorm + Dense + ReLU (like VisionEncoder); the
    per-tick vector [twist, wrench embedding, camera A, camera B] -> 1x1 conv -> the causal
    TemporalBlock stack -> Dense to ``embed_dim`` (current tick).

    Defined here (not in the training script) so the pretrained weights and the policy share ONE
    definition: exps/.../vision_color_cue/train_tcn_heads_newjig.py imports this class. Do not change
    the submodule order or names without retraining (the saved parameter tree follows them)."""
    embed_dim: int
    num_channels: tuple[int, ...]
    kernel_size: int
    dilation_base: int
    camera_feat_dim: int = 512
    camera_proj_dim: int = 64

    @nn.compact
    def __call__(self, x):
        """x: ``(*batch_shape, K, WINDOWED_TICK_DIM + 2 * camera_feat_dim)`` -> ``(*batch_shape, embed_dim)``."""
        *batch_shape, k, _ = x.shape
        x = x.reshape(-1, k, x.shape[-1])
        twist, wrench = x[..., :TWIST_FEAT_DIM], x[..., TWIST_FEAT_DIM:WINDOWED_TICK_DIM]
        cams = x[..., WINDOWED_TICK_DIM:]
        wrench_embed = WrenchEncoder()(wrench.reshape(-1, k, FT_STEPS, FT_DIM))
        per_cam = [nn.relu(nn.Dense(self.camera_proj_dim, name=f"cam{c}_proj")(
            nn.LayerNorm(name=f"cam{c}_norm")(cams[..., c * self.camera_feat_dim:(c + 1) * self.camera_feat_dim]))) for c in range(2)]
        h = jnp.concatenate([twist, wrench_embed, *per_cam], axis=-1)
        h = nn.Conv(features=self.num_channels[0], kernel_size=(1,))(h)
        for i, ch in enumerate(self.num_channels):
            h = _FlaxCausalTemporalBlock(ch, self.kernel_size, self.dilation_base ** i)(h)
        return nn.Dense(self.embed_dim)(h[:, -1, :]).reshape(*batch_shape, self.embed_dim)


def make_joint_encoder() -> JointEncoder:
    """The policy's JointEncoder, built from POLICY_INPUT (the one place its size is decided)."""
    jcfg = _tcn_config_for_window(POLICY_INPUT.vision_window, channels=POLICY_INPUT.joint_channels)
    return JointEncoder(
        embed_dim=POLICY_INPUT.joint_embed_dim, num_channels=tuple(jcfg["num_channels"]), kernel_size=jcfg["kernel_size"],
        dilation_base=jcfg["dilation_base"], camera_feat_dim=POLICY_INPUT.camera_feat_dim,
        camera_proj_dim=POLICY_INPUT.camera_proj_dim, name="joint")


@functools.lru_cache(maxsize=None)
def _load_input_scaler(checkpoint_dir: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(mean, std, clip) of the z-score the pretrained ContactStateTCN was trained
    with (``scaler.pkl`` next to its ``model_final.pt``, written by
    contact_state_tcn.py's train_final). One value per per-tick feature
    ([twist(6), wrench(40*6)] = WINDOWED_TICK_DIM, same layout as
    _windowed_tick_features). Fixed constants: never refit during RL, so the
    frozen encoder always sees inputs on the scale it was trained on."""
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


class PlaceStateEncoder(nn.Module):
    """Structure-aware state encoder for PlaceMiddleCamEnv's state (see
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
    # JOINT mode (POLICY_INPUT.joint): ONE JointEncoder over [contact window, vision window] replaces the contact TCN and the vision head; its folder (joint_warmstart) is the warm start AND
    # the home of the F/T z-score (scaler.pkl); frozen = POLICY_INPUT.joint_frozen. Otherwise the contact TCN of ENCODER_DEFAULT (+ the vision head).
    frozen: bool = POLICY_INPUT.joint_frozen if POLICY_INPUT.joint else place_config.ENCODER_DEFAULT.frozen
    warmstart_checkpoint: ClassVar[str | None] = POLICY_INPUT.joint_warmstart if POLICY_INPUT.joint else place_config.ENCODER_DEFAULT.warmstart
    # Learning-rate multiplier per encoder submodule, read generically by
    # training/mmt_online_rl.py::make_sac_state_agent (same pattern as warmstart_checkpoint).
    # (A name that is not in the agent's encoder params is ignored there; a frozen encoder gets zero gradient anyway.)
    param_lr_scales: ClassVar[dict[str, float]] = {
        **({"joint": POLICY_INPUT.encoder_lr_scale} if POLICY_INPUT.joint else {}),
        **({"ContactStateEncoder_0": POLICY_INPUT.encoder_lr_scale} if POLICY_INPUT.use_ft and not POLICY_INPUT.joint else {}),
        **({"vision": POLICY_INPUT.encoder_lr_scale} if POLICY_INPUT.use_vision and not POLICY_INPUT.joint else {}),
        **({"pool_A": POLICY_INPUT.encoder_lr_scale, "pool_B": POLICY_INPUT.encoder_lr_scale} if TOKEN_MODE else {}),
    }

    @nn.compact
    def __call__(self, observations, *args, stop_gradient: bool = False, **kwargs):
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

        # The block order/sizes come from state_layout() (the one place assemble_state writes them).
        layout = state_layout(place_config.ACTION_DEFAULT.mode)
        if s.shape[-1] != layout["size"][1]:
            raise ValueError(f"state has {s.shape[-1]} features, state_layout expects "
                             f"{layout['size'][1]} (use_ft={POLICY_INPUT.use_ft}, "
                             f"use_vision={POLICY_INPUT.use_vision}).")
        outputs = []

        if POLICY_INPUT.joint:
            # ONE TCN over both modalities: z-score the contact window with the joint encoder's own scaler (the same fixed constants as in its training), append the camera features of
            # the same 5 ticks, and run the (frozen) JointEncoder. It replaces the contact TCN and the vision head below.
            lo, hi = layout["contact"]
            contact = s[..., lo:hi].reshape(*s.shape[:-1], OBS_WINDOW_LEN, WINDOWED_TICK_DIM)
            mean, std, clip = _load_input_scaler(self.warmstart_checkpoint)
            contact = jnp.clip((contact - mean) / std, -clip, clip)
            lo, hi = layout["vision"]
            vision = s[..., lo:hi].reshape(*s.shape[:-1], POLICY_INPUT.vision_window, VISION_TICK_DIM)
            z = make_joint_encoder()(jnp.concatenate([contact, vision], axis=-1))
            outputs.append(jax.lax.stop_gradient(z) if self.frozen else z)
        elif POLICY_INPUT.use_ft:
            lo, hi = layout["contact"]
            windowed = s[..., lo:hi].reshape(*s.shape[:-1], OBS_WINDOW_LEN, WINDOWED_TICK_DIM)
            if self.warmstart_checkpoint:
                # The pretrained TCN was trained on z-scored features (see
                # _load_input_scaler): apply the SAME fixed z-score here, or its frozen
                # weights see twist ~100x too small and an off-centre wrench. Only the
                # contact window is scaled; the pose block below is passed through as is.
                mean, std, clip = _load_input_scaler(self.warmstart_checkpoint)
                windowed = jnp.clip((windowed - mean) / std, -clip, clip)
            tcn_cfg = _tcn_config_for_window(OBS_WINDOW_LEN)
            outputs.append(ContactStateEncoder(
                num_channels=tuple(tcn_cfg["num_channels"]), kernel_size=tcn_cfg["kernel_size"],
                dilation_base=tcn_cfg["dilation_base"], frozen=self.frozen)(windowed))

        lo, hi = layout["pose"]
        pose_block = s[..., lo:hi]
        outputs.append(normalize_pose_block(pose_block, place_config.ACTION_DEFAULT.mode) if POLICY_INPUT.pose_normalize else pose_block)

        if POLICY_INPUT.use_vision and TOKEN_MODE:
            # token windows (..., vision_window, N, C) -> one pooler per camera (shared over the ticks) -> (..., vision_window, 2 x 256) -> the TCN head
            pooled = [make_pooler(POLICY_INPUT.pool, name)(observations[key].astype(jnp.float32))
                      for key, name in zip(TOKEN_KEYS, ("pool_A", "pool_B"))]
            pooled = [p[0] if isinstance(p, tuple) else p for p in pooled]          # AttentionPool also returns its attention map
            outputs.append(make_vision_encoder()(jnp.concatenate(pooled, axis=-1)))
        elif POLICY_INPUT.use_vision and not POLICY_INPUT.joint:
            lo, hi = layout["vision"]
            vision = s[..., lo:hi].reshape(*s.shape[:-1], POLICY_INPUT.vision_window, VISION_TICK_DIM)
            outputs.append(make_vision_encoder()(vision))

        out = jnp.concatenate(outputs, axis=-1)
        # hil-serl's Policy passes stop_gradient=True: only the critic loss trains the shared
        # encoder; the actor reads its output as a fixed feature.
        return jax.lax.stop_gradient(out) if stop_gradient else out


def _contact_encoder_params(checkpoint_dir: str) -> dict:
    """The flax params ``{"ContactStateEncoder_0": ...}`` of a pretrained rewards/place/
    contact_state_tcn.py ContactStateTCN checkpoint (``model_final.pt`` under ``checkpoint_dir``,
    as written by that module's ``train_final``). Used by warm_start_encoder_params.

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
    from pathlib import Path

    import torch

    from src.ptr.rewards.place import contact_state_tcn as tcn_module
    from src.ptr.rewards.place.classifier_common import ChannelLayerNorm

    checkpoint_dir = Path(checkpoint_dir)
    ckpt = torch.load(checkpoint_dir / "model_final.pt", map_location="cpu", weights_only=False)
    torch_model = tcn_module._build_model(ckpt["input_dim"], window=OBS_WINDOW_LEN)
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

    block = torch_model.blocks[0]   # single TemporalBlock at OBS_WINDOW_LEN=5 -- see
                                     # _tcn_config_for_window's docstring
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

    contact_state_encoder_params = {
        "WrenchEncoder_0": wrench_encoder_params,
        "Conv_0": {"kernel": conv_kernel(torch_model.input_proj),
                   "bias": torch_model.input_proj.bias.detach().numpy()},
        "_FlaxCausalTemporalBlock_0": temporal_block_params,
        "Dense_0": {"kernel": dense_kernel(torch_model.embed_proj),
                    "bias": torch_model.embed_proj.bias.detach().numpy()},
    }
    return jax.tree_util.tree_map(
        lambda a: jnp.asarray(a, jnp.float32),
        {"ContactStateEncoder_0": contact_state_encoder_params})


def _vision_encoder_params(pretrained_dir: str, current: dict) -> dict:
    """The flax params ``{"vision": ...}`` saved by rewards/place/vision_encoder_pretrain.py
    (``vision_encoder.msgpack`` under ``pretrained_dir``). ``current`` is the agent's own freshly
    initialised ``vision`` subtree: the saved tree must have the same structure and array shapes
    (same PolicyInputConfig), else this raises instead of loading something that does not fit."""
    import flax.serialization

    saved = flax.serialization.msgpack_restore((Path(pretrained_dir) / "vision_encoder.msgpack").read_bytes())
    want = jax.tree_util.tree_map(lambda a: a.shape, current)
    got = jax.tree_util.tree_map(lambda a: tuple(a.shape), saved)
    if jax.tree_util.tree_structure(want) != jax.tree_util.tree_structure(got) or \
            jax.tree_util.tree_leaves(want) != jax.tree_util.tree_leaves(got):
        raise ValueError(f"{pretrained_dir}/vision_encoder.msgpack does not fit the policy's VisionEncoder "
                         f"(PolicyInputConfig changed since it was pretrained?)")
    return {"vision": jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), saved)}


def _joint_encoder_params(pretrained_dir: str, current: dict) -> dict:
    """The flax params ``{"joint": ...}`` saved by exps/.../vision_color_cue/train_tcn_heads_newjig.py
    (``joint_encoder.msgpack`` under ``pretrained_dir``). ``current`` is the agent's own freshly
    initialised ``joint`` subtree: the saved tree must have the same structure and array shapes
    (same PolicyInputConfig: embed dim, channels, camera dims), else this raises."""
    import flax.serialization

    saved = flax.serialization.msgpack_restore((Path(pretrained_dir) / "joint_encoder.msgpack").read_bytes())
    want = jax.tree_util.tree_map(lambda a: a.shape, current)
    got = jax.tree_util.tree_map(lambda a: tuple(a.shape), saved)
    if jax.tree_util.tree_structure(want) != jax.tree_util.tree_structure(got) or \
            jax.tree_util.tree_leaves(want) != jax.tree_util.tree_leaves(got):
        raise ValueError(f"{pretrained_dir}/joint_encoder.msgpack does not fit the policy's JointEncoder "
                         f"(PolicyInputConfig joint_embed_dim / joint_channels / camera dims changed since it was trained?)")
    return {"joint": jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), saved)}


def _attention_pool_params(run_dir: str, current: dict) -> dict:
    """``{"pool_A": ..., "pool_B": ...}``: the reward run's attention (``pool.*`` of holeA.pt / holeB.pt, converted by rewards/place/jax_attention_pool.py) as the starting point of the policy's
    trainable attention. Raises if the shapes do not fit the agent's own freshly initialised poolers."""
    import json
    from src.ptr.rewards.place.jax_attention_pool import load_pool
    run = Path(run_dir)
    holes = json.loads((run / "config.json").read_text())["holes"]
    out = {}
    for name, hole in (("pool_A", "A"), ("pool_B", "B")):
        _, params, _ = load_pool(run / holes[hole]["weights"])
        saved = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float32), params["params"])
        if jax.tree_util.tree_map(lambda a: a.shape, saved) != jax.tree_util.tree_map(lambda a: a.shape, current[name]):
            raise ValueError(f"{run}/{holes[hole]['weights']} does not fit the policy's {name} (token_dim / pooler size changed?)")
        out[name] = saved
    return out


def warm_start_encoder_params(agent, checkpoint_dir: str):
    """Inject the pretrained encoder weights into ``agent``'s PlaceStateEncoder params and return
    a NEW agent (params/target_params are immutable pytrees, so this doesn't mutate ``agent``):

      * contact head (if use_ft): the rewards/place/contact_state_tcn.py checkpoint in
        ``checkpoint_dir`` (``model_final.pt`` + ``scaler.pkl``);
      * vision head (if use_vision and ``POLICY_INPUT.vision_warmstart``): the
        rewards/place/vision_encoder_pretrain.py output directory.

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
    """
    current = agent.state.params["modules_actor"]["encoder"]
    new_encoder_params = {}
    if POLICY_INPUT.joint:
        # one pretrained JointEncoder replaces the contact TCN and the vision head (checkpoint_dir = joint_warmstart)
        new_encoder_params.update(_joint_encoder_params(checkpoint_dir, current["joint"]))
    elif POLICY_INPUT.use_ft:
        new_encoder_params.update(_contact_encoder_params(checkpoint_dir))
    if POLICY_INPUT.use_vision and not POLICY_INPUT.joint and POLICY_INPUT.vision_warmstart and POLICY_INPUT.pool in ("frozen", "attention", "resnet_tcn"):
        # (the head was fitted to attention / ResNet features: not loaded for fixed_map, which starts from random weights)
        new_encoder_params.update(_vision_encoder_params(POLICY_INPUT.vision_warmstart, current["vision"]))
    if TOKEN_MODE and POLICY_INPUT.pool == "attention":
        new_encoder_params.update(_attention_pool_params(POLICY_INPUT.attention_run_dir, current))
    if not new_encoder_params:
        return agent   # nothing to warm-start in this variant

    def replace_encoder(params):
        # Only the pretrained heads are replaced: keep any other encoder subtree as it is.
        encoder = {**params["modules_actor"]["encoder"], **new_encoder_params}
        return {**params, "modules_actor": {**params["modules_actor"], "encoder": encoder}}

    new_state = agent.state.replace(
        params=replace_encoder(agent.state.params),
        target_params=replace_encoder(agent.state.target_params))
    return agent.replace(state=new_state)


PlaceStateEncoder.warm_start = staticmethod(warm_start_encoder_params)


class PlaceMiddleCamEnv(MmtOnlineRlEnv):
    """Placing task, self-contained (env config + reward + state/action assembly
    all in one place -- see module docstring). DRAFT -- see module docstring for
    what's still a placeholder."""

    # RL hyperparameters — override the training script's built-in flag defaults;
    # explicit CLI flags still win. (hil-serl DefaultTrainingConfig values, except
    # training_starts -- raised from PickEnv's copied 100 since place's contact-rich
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
    # training_starts=3000 = 20 full-length episodes at max_traj_length=150 (it was 30 episodes
    # at the earlier horizon of 100) -- scale it with the horizon.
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
    # make_sac_state_agent) -- nothing else needed here on PlaceMiddleCamEnv itself.
    encoder_cls = PlaceStateEncoder
    # Read via getattr(task, "batch_augment_fn", None) in training/mmt_online_rl.py::main(): the learner's pose-offset augmentation (PoseCalibrationNoiseConfig), None when off.
    batch_augment_fn = (PoseOffsetAugment(place_config.POSE_CALIBRATION_NOISE_DEFAULT, place_config.ACTION_DEFAULT.mode)
                        if place_config.POSE_CALIBRATION_NOISE_DEFAULT.enabled else None)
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
    ):
        # Captured once per process/env construction, matching the rest of
        # place_config's edit-config-then-restart convention.
        self.action_config = place_config.ACTION_DEFAULT
        self._seat_calibrated = False                    # see _calibrate_seat_target()
        self._seat_applied = False                       # True once a real seated position replaced the target (not set for a fake env)
        self._seat_bias_center = np.zeros(3)             # chassis-frame offset added to the reset's target-bias center
        if abs(self.action_config.fixed_downward_speed) > MAX_SPEED:
            raise ValueError(
                "Place fixed_downward_speed exceeds MAX_SPEED: "
                f"{self.action_config.fixed_downward_speed} vs {MAX_SPEED}")
        if self.action_config.max_orientation_hold_rate > MAX_ANGULAR_SPEED:
            raise ValueError(
                "Place max_orientation_hold_rate exceeds MAX_ANGULAR_SPEED: "
                f"{self.action_config.max_orientation_hold_rate} vs {MAX_ANGULAR_SPEED}")

        # Raises if mmt_zebase's controller gains drifted from the tuned tag; the returned
        # summary is shown to the operator at the teleop confirmation below.
        gains_summary = place_config.check_zebase_gains(arm)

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
                "\n\n  Controller gains this run assumes the robot is running (confirm "
                "they match the robot's config):"
                f"\n{gains_summary}"
                "\n" + "=" * 72)
            while input("Teleop TCP + compliance + gains confirmed? type 'yes' to continue: "
                       ).strip().lower() != "yes":
                pass

        config = MmtEnvConfig(
            # fixed-horizon [twist,wrench] window + current (unwindowed) pose, see
            # assemble_state -- pose dim depends on action mode (_POSE_FEAT_DIMS).
            state_dim=state_layout(self.action_config.mode)["size"][1],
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
            max_traj_length=200,   # episode truncation horizon: 200 steps = 40 s at 5 Hz (2026-11-25, was 150; 2026-11-19 was 100)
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
            # Posture of the one-time base positioning (see PlaceResetConfig.reset_posture_name):
            # "ptr_top_down_cam_mid" (the per-episode reset has no planned move).
            reset_posture_name=place_config.RESET_DEFAULT.reset_posture_name,
            # The held part + its dominant arm, attached for the duration of the
            # arm-move reset below (see GRASPED_OBJECT_NAME's docstring).
            grasped_object_name=GRASPED_OBJECT_NAME,
            grasped_object_dominant_arm_part_name=f"{arm}_arm",
            # Inert default -- _reset_robot() always overrides arm_move_phases explicitly via
            # _arm_move_phases_for_reset() (adds this reset's target_bias).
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
        # src/ptr/config/place_config.py -- the SAME dataclass
        # tests/1test_success_reward.py builds its reward from. Optionally
        # wrapped in PlaceDistanceShapedReward (see that class's own
        # docstring) -- opt-in per place_config.DEFAULT.use_distance_shaping,
        # off by default (reward_fn is then just the classifier, unchanged).
        fusion = place_config.FUSION_REWARD_DEFAULT
        if fusion.run_dir is not None:
            # Live pose + vision + F/T reward (hole A/B outputs): success = min(A, B) held, reward =
            # mean(A, B) -- see FusionRewardConfig. It reads the three camera frames and the
            # Δ-corrected target-frame pose (_eef_target_T_chassis) from each status.
            _classifier = PlaceFusionSuccessClassifier(
                run_dir=fusion.run_dir,
                arm=arm,
                device=fusion.device,
                num_threads=fusion.num_threads,
                success_prob_threshold=fusion.success_prob_threshold,
                success_window=fusion.success_window,
                grace_period_seconds=fusion.grace_period_seconds,
                reward_mode=fusion.reward_mode,
                target_pose_fn=_eef_target_T_chassis,
                policy_vision_run_dir=getattr(fusion, "policy_vision_run_dir", None),
                policy_pool=("resnet_gap" if POLICY_INPUT.use_vision and POLICY_INPUT.pool == "resnet_tcn" else getattr(fusion, "policy_pool", "torch")),
            )
        else:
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
        # Progress reward state (ProgressRewardConfig): the last phi and the window of raw min(A, B) it is averaged over.
        self._phi_hist: deque = deque(maxlen=place_config.PROGRESS_REWARD_DEFAULT.smooth_steps)
        self._phi_prev: float | None = None
        if place_config.PROGRESS_REWARD_DEFAULT.scale > 0.0 and not isinstance(_classifier, PlaceFusionSuccessClassifier):
            raise ValueError("ProgressRewardConfig.scale > 0 needs the fusion reward (FUSION_REWARD_DEFAULT.run_dir) for its per-hole scores; set scale=0 to turn it off.")
        if place_config.PROGRESS_REWARD_DEFAULT.scale > 0.0 and place_config.FUSION_REWARD_DEFAULT.reward_mode != "sparse":
            raise ValueError("ProgressRewardConfig is added on top of the SPARSE reward (1.0 on success, else 0); FUSION_REWARD_DEFAULT.reward_mode must be 'sparse'.")
        # First-hole bonus (FirstHoleRewardConfig): needs the per-hole scores of the fusion classifier.
        self._first_hole_classifier = _classifier
        self._first_hole_bonus: FirstHoleBonus | None = None
        if place_config.FIRST_HOLE_REWARD_DEFAULT.reward > 0.0:
            if not isinstance(_classifier, PlaceFusionSuccessClassifier):
                raise ValueError("FirstHoleRewardConfig.reward > 0 needs the fusion reward (FUSION_REWARD_DEFAULT.run_dir) for its per-hole scores; set reward=0 to turn it off.")
            if place_config.FUSION_REWARD_DEFAULT.reward_mode != "sparse":
                raise ValueError("FirstHoleRewardConfig is added on top of the SPARSE reward (1.0 on success, else 0); FUSION_REWARD_DEFAULT.reward_mode must be 'sparse'.")
            self._first_hole_bonus = FirstHoleBonus(place_config.FIRST_HOLE_REWARD_DEFAULT, len(_classifier.hole_names))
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
        # Fixed-horizon observation window (see assemble_state) -- cleared and
        # re-padded each episode in reset().
        self._obs_window: deque = deque(maxlen=OBS_WINDOW_LEN)
        # Same for the vision window; its features come from the reward classifier's shared
        # (memoized) ResNet pass, so use_vision needs the fusion reward.
        self._vision_window: deque = deque(maxlen=POLICY_INPUT.vision_window)
        self._token_window = {h: deque(maxlen=POLICY_INPUT.vision_window) for h in "AB"}      # token mode: one window per hole camera
        self._last_tokens = None
        self._vision_source = None
        if POLICY_INPUT.use_vision:
            if not isinstance(_classifier, PlaceFusionSuccessClassifier):
                raise ValueError("PolicyInputConfig.use_vision needs the fusion reward "
                                 "(FUSION_REWARD_DEFAULT.run_dir) as its ResNet feature source.")
            if TOKEN_MODE:
                holes = _classifier._predictor.holes
                for h, grid in zip("AB", POLICY_INPUT.token_grids):
                    if tuple(holes[h]["token_grid"]) != tuple(grid) or int(_classifier._predictor.config["token_dim"]) != POLICY_INPUT.token_dim:
                        raise ValueError(f"PolicyInputConfig.token_grids/token_dim {POLICY_INPUT.token_grids}/{POLICY_INPUT.token_dim} do not match the reward run "
                                         f"(hole {h}: grid {holes[h]['token_grid']}, token_dim {_classifier._predictor.config['token_dim']}).")
            elif _classifier.vision_dim != VISION_TICK_DIM:
                raise ValueError(
                    f"the reward run's vision feature is {_classifier.vision_dim}-d but "
                    f"PolicyInputConfig expects {VISION_TICK_DIM} "
                    f"({POLICY_INPUT.n_cameras} cameras x {POLICY_INPUT.camera_feat_dim}).")
            self._vision_source = _classifier
        # mobile_base_calibration_count right after reset_base_to_start() moved the base (None if
        # this process never moved it). Any calibration from before that move is stale, so
        # _require_valid_calibration() demands the count advance past it -- i.e. the operator
        # re-ran "Calibrate Mobile Base" in the visualizer's Online RL Reset UI.
        self._calibration_count_at_base_move: int | None = None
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

          "auto"   -- _require_valid_calibration(), then reset_base_arm() runs the 4-stage
                     RESET_ARM_MOVE_PHASES (back off, return to posture, demonstration
                     hover move, descend), waiting EPISODE_RESET_WAIT_SECONDS, THEN settle
                     (cfg.reset_settle_seconds). No calibration is ever requested here.
          "manual" -- skip all of the above; see _reset_manual().

        The object is assumed already grasped (magnet ON) BEFORE the run starts
        (the operator engages it once, manually) and stays engaged/untouched
        across every episode, so there is nothing for reset() to do to the
        gripper under either mode -- unlike PickEnv._reset_robot(), which
        releases/re-engages every episode because pick drops and re-grasps a
        fresh object each time.

        Under "auto" the mobile-base calibration must ALREADY be valid (see
        _require_valid_calibration()); assemble_state() and the demonstration move both depend on
        it.

        ``target_bias_override``, if given, is used VERBATIM instead of
        calling ``_sample_target_bias()`` -- lets a caller (via ``reset()``'s
        own ``options={"target_bias": ...}``, see that method) replay the
        EXACT same randomized initial configuration on a later reset, e.g. to
        run two different policies from the same start for a paired A/B
        comparison (see ``mmt_online_rl_residual_compare_eval.py``). Returns the
        target_bias actually used (``None`` under ``reset_mode == "manual"``,
        which has no bias concept at all) so a caller can capture ONE
        randomly-sampled reset's bias and feed it back in as the override on
        a subsequent reset."""
        reset_cfg = place_config.RESET_DEFAULT
        if reset_cfg.reset_mode == "manual":
            self._reset_manual()
            return None
        cfg = self.cfg
        self._require_valid_calibration()
        seat_flag = os.environ.get("PTR_SEAT_CALIBRATION")   # "1" on / "0" off overrides the config flag
        if (reset_cfg.seat_calibration_prompt if seat_flag not in ("0", "1") else seat_flag == "1") and not self._seat_calibrated:
            self._calibrate_seat_target()
        target_bias = (
            target_bias_override if target_bias_override is not None
            else self._sample_target_bias())
        # Mobile-base calibration at THIS reset (2026-11-25, eval option --calibrate_base_each_reset): PTR_CALIBRATE_EVERY_EPISODE "1" on / "0" off overrides the config flag
        # PlaceResetConfig.calibrate_every_episode (False). Off = the old behaviour (the reset never calibrates; the operator calibrates from the visualizer).
        cal_flag = os.environ.get("PTR_CALIBRATE_EVERY_EPISODE")
        request_calibration = (reset_cfg.calibrate_every_episode if cal_flag not in ("0", "1") else cal_flag == "1") and not getattr(self, "fake_env", False)
        previous_calibration_count = (self._status or {}).get("mobile_base_calibration_count", -1)
        self.reset_base_arm(
            wait_seconds=EPISODE_RESET_WAIT_SECONDS_WITH_CALIBRATION if request_calibration else EPISODE_RESET_WAIT_SECONDS,
            arm_move_phases=_arm_move_phases_for_reset(target_bias, perform_mobile_base_calibration=request_calibration))
        if request_calibration:
            self._confirm_mobile_base_calibration(previous_calibration_count)
        time.sleep(max(0.0, cfg.reset_settle_seconds))
        return target_bias

    def _confirm_mobile_base_calibration(self, previous_count: int) -> None:
        """After a reset_base_arm() whose "demonstration" phase requested calibration (reset_base_arm() polled the status just before returning). Raises rather than continuing on a stale or failed
        calibration: the count must have advanced and mobile_base_calibration_valid must be true (same checks as place_middle's method of this name)."""
        status = self._status or {}
        if status.get("mobile_base_calibration_count", previous_count) == previous_count:
            raise RuntimeError("Mobile-base calibration was requested this reset but mobile_base_calibration_count did not advance -- check the mmt_zebase terminal / pose-estimation module.")
        if not status.get("mobile_base_calibration_valid"):
            raise RuntimeError("Mobile-base calibration attempt failed (mobile_base_calibration_valid=False) -- check the mmt_zebase terminal for the pose-estimation failure before retrying.")

    def _calibrate_seat_target(self) -> None:
        """Once per process, at the first reset (config flag ``seat_calibration_prompt``, default on; PTR_SEAT_CALIBRATION=0/1 overrides): the operator teleoperates the held object into the seat and types 'yes'; this reads
        the Δ-corrected seated tip pose, then applies seat_calibration(): EEF target xyz := the seated position (in place, so every reader of DEMONSTRATED_CHASSIS_T_EEF_TARGET sees it) and
        the chassis-frame offset is added to the reset's target-bias center. Lives in this process only; nothing is written to the config files (the values are printed)."""
        if getattr(self, "fake_env", False):
            print("Seat calibration skipped (no robot connection).")
            self._seat_calibrated = True
            return
        while True:
            print(
                "\n" + "=" * 72 +
                "\n  SEAT CALIBRATION: teleoperate the held object into the SEATED (inserted) configuration,"
                "\n  then release the push (no extra force) and keep the arm still."
                "\n" + "=" * 72)
            while input("Object seated and still? type 'yes' to read the pose: ").strip().lower() != "yes":
                pass
            self._poll_status()
            status = self._status or {}
            if not status.get("mobile_base_calibration_valid", False):
                raise RuntimeError("Seat calibration needs a valid mobile-base calibration (mobile_base_calibration_valid=False).")
            delta = np.asarray(status.get("chassis_T_demonstrated_chassis", np.zeros(6)), np.float64)
            result = seat_calibration(delta, self.current_ee_pose(), DEMONSTRATED_CHASSIS_T_EEF_TARGET)
            if float(np.linalg.norm(result["offset"])) > SEAT_CALIBRATION_MAX_OFFSET:
                print(f"The seated position is {np.linalg.norm(result['offset']) * 1000:.0f} mm from the configured target "
                      f"(limit {SEAT_CALIBRATION_MAX_OFFSET * 1000:.0f} mm) -- not applied. Seat the object again.")
                continue
            break
        old_target = DEMONSTRATED_CHASSIS_T_EEF_TARGET.copy()
        DEMONSTRATED_CHASSIS_T_EEF_TARGET[:] = result["new_target"]
        self._seat_bias_center = result["chassis_bias"]
        self._seat_calibrated = True
        self._seat_applied = True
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
        # Without a seated-object calibration, the start is shifted by the fixed (x, y) offset PlaceResetConfig.no_seat_xy_bias (chassis frame, meters). With the seated check done, the target
        # is the seated position (and _seat_bias_center is added), so this offset is not used.
        xy_bias = np.zeros(3)
        if not self._seat_applied:
            xy_bias[:2] = reset_cfg.no_seat_xy_bias
        center = np.concatenate([
            np.asarray(reset_cfg.random_target_bias_xyz_center, np.float64) + self._seat_bias_center + xy_bias, np.zeros(3)])
        # The center is a FIXED offset -- here the +z hover lift of the demonstration stage (see
        # RESET_ARM_MOVE_PHASES) -- so it applies regardless of random_target_bias_reset; only the
        # random draw around it is gated by that flag.
        rand_flag = os.environ.get("PTR_RANDOM_RESET")   # "0" off / "1" on overrides the config flag (eval: --norandom_reset sets "0")
        random_reset = reset_cfg.random_target_bias_reset if rand_flag not in ("0", "1") else rand_flag == "1"
        random_on = random_reset and (
            np.any(xyz_range) or np.any(rpy_range))
        if not random_on:
            center[2] += reset_cfg.no_random_z_bias   # fixed start (eval --norandom_reset): extra z offset, chassis frame, negative = down
        if not random_on and not np.any(center):
            return no_bias
        enabled = _INTERVENTION_COMPONENTS[self.action_config.mode]
        mask = np.zeros(6, bool)
        mask[enabled] = True
        # Mask only the RANDOM part (directions the policy cannot command); the fixed center must
        # survive in every action mode -- zeroing it in "3D" would turn the 12 cm descent into a
        # push into the jig.
        draw = (np.where(mask, self.np_random.uniform(
                    -np.concatenate([xyz_range, rpy_range]),
                    np.concatenate([xyz_range, rpy_range])), 0.0)
                if random_on else np.zeros(6))
        bias = center + draw
        print(f"Demonstration-move target bias ({self.action_config.mode} "
              f"action space): xyz={format_floats(bias[:3])} m "
              f"rpy={format_floats(np.degrees(bias[3:]))} deg")
        return tuple(float(v) for v in bias)

    def _render_payload_extras(self, status: dict) -> dict:
        """Fusion-reward payload for tests/reward_viewer_while_learning.py: the camera frames
        (left wrist, head, right wrist; shrunk so the IPC message stays small), the crop boxes in
        the shrunk pixels, and the per-hole probabilities of THIS tick. ``hole_probabilities`` is
        memoized per timestamp, so this does not run the model a second time."""
        reward_fn = self.reward_fn
        if not isinstance(reward_fn, PlaceFusionSuccessClassifier):
            return {}
        import cv2
        predictor = reward_fn._predictor
        order = [c for c in ("rgb_left_wrist", "rgb", "rgb_right_wrist") if c in predictor.cameras]
        order += [c for c in predictor.cameras if c not in order]
        cams = []
        for cam in order:
            rgb = status.get(cam)
            if rgb is None or getattr(rgb, "size", 0) == 0:
                cams.append((cam, None, None))
                continue
            rgb = np.asarray(rgb)
            scale = _RENDER_PANEL_HEIGHT / rgb.shape[0]
            small = cv2.resize(rgb, (max(1, int(rgb.shape[1] * scale)), _RENDER_PANEL_HEIGHT),
                               interpolation=cv2.INTER_AREA)
            roi = predictor.rois.get(cam)
            cams.append((cam, small, None if roi is None else tuple(int(v * scale) for v in roi)))
        return {"fusion": {
            "cams": cams,
            "hole_names": list(reward_fn.hole_names),
            "hole_probs": np.asarray(reward_fn.hole_probabilities(status), np.float32),
            "success_window": reward_fn.success_window,
        }}

    def _require_valid_calibration(self) -> None:
        """Raise unless the mobile-base calibration is valid AND newer than the last base move.

        The per-episode reset never calibrates, but its "demonstration" stage targets
        Δ * (demonstrated arm-tip pose) with Δ = chassis_T_demonstrated_chassis, which mmt_zebase
        silently takes as identity if no calibration ever ran -- a hover 'above the jig' computed
        from a wrong Δ could put the following 12 cm descent into the jig. So refuse to move:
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

    def _build_observation_space(self) -> DictSpace:
        """The base space ({"state": ...}) plus, in token mode, the two token windows (float16, (vision_window, N, token_dim))."""
        space = super()._build_observation_space()
        if not TOKEN_MODE:
            return space
        spaces = dict(space.spaces)
        for key, (gh, gw) in zip(TOKEN_KEYS, POLICY_INPUT.token_grids):
            spaces[key] = Box(-np.inf, np.inf, (POLICY_INPUT.vision_window, gh * gw, POLICY_INPUT.token_dim), np.float16)
        return DictSpace(spaces)

    def _read_observation(self) -> dict:
        obs = super()._read_observation()
        if TOKEN_MODE and not self.fake_env:
            obs.update(_vision_token_obs(self))
        return obs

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
            print(f"[PlaceMiddleCamEnv] Final approach to '{RESET_FINAL_BASE_FRAME}': "
                 f"attempt {attempt + 1}/{NUM_FINAL_APPROACH_ATTEMPTS}...")
            self.reset_base_arm(
                reset_base_pose_named_frame=RESET_FINAL_BASE_FRAME,
                reset_base=True, reset_arm=False, arm_move_phases=())
        self._calibration_count_at_base_move = int(
            (self._status or {}).get("mobile_base_calibration_count", 0))
        print("[PlaceMiddleCamEnv] Base repositioned -- run 'Calibrate Mobile Base' in the "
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
        override on a later reset -- see ``mmt_online_rl_residual_compare_eval.py``."""
        self._gym_reset_seed(seed)
        self._t = 0
        if self._first_hole_bonus is not None:
            self._first_hole_bonus.reset()   # the first-hole bonus can be paid again in the new episode
        self._phi_hist.clear()   # progress reward: no potential yet after a reset
        self._phi_prev = None
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        self._prev_quat = None   # first assemble_state() this episode has no prior sign to match
        self._obs_window.clear()   # next assemble_state() pads by repeating the first tick
        self._vision_window.clear()
        for w in self._token_window.values():
            w.clear()
        self._last_tokens = None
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
        if TOKEN_MODE and not self.fake_env:
            flat.update(_vision_token_obs(self))
        return flat, {"target_bias": target_bias}

    def _progress_potential(self) -> float | None:
        """phi(s) of the progress reward: the mean of the last ProgressRewardConfig.smooth_steps raw min(A, B) of the success classifier (memoized per status, no extra model pass). None when the
        reward is off, in fake_env, or the reward has no per-hole score."""
        cfg = place_config.PROGRESS_REWARD_DEFAULT
        if cfg.scale <= 0.0 or self.fake_env or self._status is None:
            return None
        self._phi_hist.append(float(self.reward_fn.success_probability(self._status)))
        return float(np.mean(self._phi_hist))

    def _in_alignment_band_now(self) -> bool:
        """True iff the gripper tip, as measured in the CURRENT status (read after this step's action), is in the alignment band of the jig target (see _in_alignment_band /
        AlignmentBandConfig). Composed through _eef_target_T_chassis exactly like _within_state_range and assemble_state, so it uses the same calibration-corrected jig frame; False when the mobile-base
        calibration is not valid (no jig-frame pose then, so no bonus)."""
        eef_target_T_chassis = _eef_target_T_chassis(self._status or {})
        if eef_target_T_chassis is None:
            return False
        return _in_alignment_band(_compose_rpy_poses(eef_target_T_chassis, self.current_ee_pose()))

    def _within_state_range(self, twist: np.ndarray) -> bool:
        """True iff (a) the EE position PREDICTED after this step (current pos +
        linear twist * dt) stays within the per-axis STATE_RANGE_LO/STATE_RANGE_HI
        box in the EEF-TARGET FRAME (relative to ITS OWN ORIGIN: position [0,0,0],
        identity orientation)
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
        if not (np.all(predicted_position >= STATE_RANGE_LO)
                and np.all(predicted_position <= STATE_RANGE_HI)):
            self._log_state_range_transition(
                False,
                f"predicted position {format_floats(predicted_position)} m "
                f"(eef-target frame) is outside the box lo={format_floats(STATE_RANGE_LO)} "
                f"hi={format_floats(STATE_RANGE_HI)} m")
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
                print(f"[PlaceMiddleCamEnv] state back IN range after "
                      f"{self._state_out_of_range_streak} consecutive "
                      "out-of-range step(s).")
            self._state_out_of_range_streak = 0
        else:
            self._state_out_of_range_streak += 1
            if (self._state_out_of_range_streak == 1
                    or self._state_out_of_range_streak % 100 == 0):
                print(f"[PlaceMiddleCamEnv] state OUT OF RANGE "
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
        offline analysis (e.g. ``tests/reset_robot.py``'s ``--iterations``),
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
                twist = _hold_twist()   # would leave the STATE_RANGE_LO/HI box -> hold this step
        command = self._twist_to_command(twist)
        if not self.fake_env:
            self._send_action(command, self._obs_timestamp, self.tcp)
        self._sleep_to_control_rate(step_start)

        flat = self._read_observation()
        self._maybe_publish_pose_action_frame(twist, state_in_range)

        reward = self.reward(self._status, command)
        terminated = self._compute_terminated(self._status)
        reward = _apply_out_of_range_reward(reward, terminated, state_in_range)
        in_band = False if self.fake_env else self._in_alignment_band_now()
        reward = _apply_alignment_bonus(reward, terminated, state_in_range, in_band)
        if self._first_hole_bonus is not None and not self.fake_env and self._status is not None:
            reward = float(reward + self._first_hole_bonus.update(self._first_hole_classifier.hole_probabilities(self._status)))   # scores are memoized per status
        phi = self._progress_potential()
        reward = float(reward + _progress_reward(self._phi_prev, phi, terminated, state_in_range))
        self._phi_prev = phi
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
        # separately since it's a different (and today easy-to-miss -- see
        # tests/4test_onlinerl_loop.py's loud-print handling) condition from the hard latch.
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
