"""Task config for the fixed-gripper picking task.

Loaded by ``src/ptr/training/mmt_online_rl.py`` via ``--task pick`` (dynamic import
of this module — no registry). Exposes the task contract:
``env_config``, ``make_reward()``, ``hyperparams``, ``demo_paths``.

State (per MmtEnvConfig): relative EE position only (pose − object), no
twist/gripper/F-T — same shape as ``ReachEnv`` (envs/mmt_online_rl_reach_env.py).
Fixed (contact/magnetic)
gripper -> arm-only 6-DoF action space collapsed to 3D translation, plain SAC.
F/T is not part of the policy state; it is read only by ``make_reward()`` for
grasp-success gating — see ``assemble_state()``.
"""
from __future__ import annotations

import numpy as np

from src.ptr.config.robot_config import TELEOP_MAX_TRANSLATION_VELOCITY
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig
from src.ptr.rewards.gripper import GripperPositionDetector
from src.ptr.rewards.pick_success_classifier_state import PickSuccessClassifier

ARM = "right"

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Fallback object position in the chassis frame, used only until the first
# on-demand pose estimate lands (env.object_position is None) or if an
# estimate ever fails to find the part -- see env_config.estimate_object_pose_on_reset
# and MmtOnlineRlEnv._estimate_object_pose(). The state is the tool position
# RELATIVE to whichever of the two is in effect.
OBJECT_POSITION = np.array([0.0, 0.0, 0.0], dtype=np.float32)

# Reachable pick box around the object (meters, per axis): the policy is assumed to
# start within this range of the object, and the state is clipped to it by the env.
STATE_RANGE = 0.5

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action maps to.
# Use the SpaceMouse teleop arm limit so the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 * 0.5 = 0.0625 m/s

env_config = MmtEnvConfig(
    state_dim=3,                             # relative EE position [x, y, z]
    state_low=(-STATE_RANGE,) * 3,
    state_high=(STATE_RANGE,) * 3,
    arm_action_dim=3,                        # policy outputs 3D translation -> linear velocity (xyz)
    command_mode="velocity",                 # -> send_command() (reference TWIST to the admittance
                                             #    controller). 
    gripper_control="fixed",                 # contact/magnetic grasp; no gripper action
    arm=ARM,
    control_hz=5.0,
    max_traj_length=100,
    # reset(): print a reminder for the operator to home the arm manually (mmt_zebase
    # visualizer's Postures window), then release + re-arm the magnet, settle.
    arm_gripper_on_reset=True,               # magnetic gripper: release then re-energize (ON) at reset
    gripper_engage_position=0.0,             # magnet ON ~= 0 (virtual-joint min)
    reset_settle_seconds=1.0,
    estimate_object_pose_on_reset=True,      # replaces the fixed OBJECT_POSITION stand-in
                                             # with a live estimate once reset settles
                                             # into its randomized base pose.
    # Chassis-frame safety box, centered on the gripper tip at each episode start:
    # reset() sets workspace_lo/hi = current_ee_xyz ± workspace_half_extent. A 0.3 m
    # half-extent per axis keeps the arm within reach of its start pose.
    # TODO[mmt-zebase]: set max_force_n before hardware (safety).
    workspace_half_extent=(0.3, 0.3, 0.3),
)


def denormalize_action(env, action) -> np.ndarray:
    """Map the normalized policy action [-1,1] to a physical end-effector TWIST
    (linear velocity, m/s) over the dims the policy controls — here the 3 translation
    axes. This is MODE-AGNOSTIC: the env augments it to a full 6-DoF twist (zero
    angular velocity, so the tool does not spin), then either sends it straight as a
    twist (velocity mode -> admittance/compliant control) or integrates it to an
    absolute pose (position mode). Compliance F/T targets are appended by the env when
    ``enable_compliance`` is set.

    Returns the (arm_action_dim,) linear-velocity vector; the tool moves at
    ``action * MAX_SPEED`` m/s (i.e. ``action * MAX_SPEED / control_hz`` per tick).

    NOTE: returning a POSE here while command_mode="velocity" would ship the absolute
    orientation as an ANGULAR VELOCITY through send_command -> a fast EE spin. Keep this
    a twist; the env owns the twist->pose mapping for position mode."""
    return (np.clip(np.asarray(action, np.float32), -1.0, 1.0) * MAX_SPEED).astype(np.float32)


def normalize_action(env, status):
    """Inverse of denormalize_action for SERVER-SIDE interventions: recover the human's
    linear-velocity action from the ZZK server's executed-action feedback, mapped back
    to the policy's [-1,1].

    Reads status["executed_parts_reference_motions"] — a ring buffer, oldest first, of
    samples each tagged with a "source" (TELEOP_SOURCE for teleop) and, per part, an
    applied "chassis_V_tcp" twist when velocity_command_valid (see
    zzk_api_client.py::_extract_executed_parts_reference_motions). Averages the linear
    part of chassis_V_tcp over the teleop-sourced samples for this arm since the last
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
            velocities.append(np.asarray(v, np.float32)[:3])   # linear part only
    if not velocities:
        return None
    v_mean = np.mean(velocities, axis=0)
    return np.clip(v_mean / MAX_SPEED, -1.0, 1.0).astype(np.float32)   # (3,) normalized


def assemble_state(env, structured) -> np.ndarray:
    """Picking state (v1) = tool POSITION relative to the object, in the object
    frame (chassis-aligned). The env clips it to [-STATE_RANGE, STATE_RANGE] per axis.

    The object position is env.object_position (the live estimate from the last
    reset's _estimate_object_pose(), chassis frame) when available, falling back to
    the fixed OBJECT_POSITION otherwise (fake_env, loopback without estimation
    enabled, or before the first successful estimate).

    F/T is NOT in the policy state here — it is used only by the reward for grasp
    success. (Add pose orientation / gripper / F/T back into the state later if the
    reaching policy needs them.)
    """
    object_position = (env.object_position if env.object_position is not None
                       else OBJECT_POSITION)
    ee_pos = env.pose_feature(structured)[:3]          # chassis_T_gripper_tip position (m)
    return (ee_pos - object_position).astype(np.float32)  # (3,) -> env clips to state bounds


def make_reward() -> PickSuccessClassifier:
    """Grasp-success reward: vertical F/T (payload weight) gated on gripper-closed.

    Episode success (termination) requires a SUSTAINED grasp: P(success) >= 0.8 for the
    last 5 steps (= 1 s at 5 Hz control) — a momentary force spike does not count.

    Reads ``env_config.arm``, NOT the module constant ``ARM`` -- ``build_env``
    (``_common.py``) overrides ``env_config.arm`` from the CLI/robots.yaml profile
    BEFORE calling this (e.g. ``--robot loopback`` resolves to "left", not this
    module's default "right"). Reading ``ARM`` directly here would build a reward
    that inspects the wrong arm's force/gripper while the env actually commands the
    resolved one.
    """
    return PickSuccessClassifier(
        arm=env_config.arm,
        frame="gripper_tip_in_chassis",   # gravity-aligned; matches env ft_frame
        gripper_detector=GripperPositionDetector.magnetic(closed_below=0.2),
        success_prob_threshold=0.8,       # sustained-grasp gate ...
        success_window=5,                 # ... over 5 steps = 1 s at control_hz=5
    )


# RL hyperparameters — override the training script's built-in flag defaults;
# explicit CLI flags still win. (hil-serl DefaultTrainingConfig values.)
hyperparams = dict(
    batch_size=256,
    cta_ratio=2,
    training_starts=100,
    steps_per_update=50,
)

# Pickled demo transitions for the demo buffer (fill after teleop demo collection).
demo_paths: tuple[str, ...] = ()
