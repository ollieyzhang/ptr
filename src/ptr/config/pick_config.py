"""Task config for the fixed-gripper picking task.

Loaded by ``src/ptr/training/mmt_online_rl.py`` via ``--task pick`` (dynamic import
of this module — no registry). Exposes the task contract:
``env_config``, ``make_reward()``, ``hyperparams``, ``demo_paths``.

State (per MmtEnvConfig): pose + gripper + F/T("mean"), no twist. Fixed
(contact/magnetic) gripper -> arm-only 6-DoF action, plain SAC.
"""
from __future__ import annotations

import numpy as np

from src.ptr.config.robot_config import TELEOP_MAX_TRANSLATION_VELOCITY
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig
from src.ptr.rewards.gripper import GripperPositionDetector
from src.ptr.rewards.pick_success_classifier_state import PickSuccessClassifier

ARM = "right"

# Fixed object position in the chassis frame. The state is the tool position
# RELATIVE to this. TODO: set to the real object location (replace with a
# vision / object-pose estimate later — see the object-pose feature follow-up).
OBJECT_POSITION = np.array([0.0, 0.0, 0.0], dtype=np.float32)

# Reachable pick box around the object (meters, per axis): the policy is assumed to
# start within this range of the object, and the state is clipped to it by the env.
STATE_RANGE = 0.5

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action maps to.
# Use the SpaceMouse teleop arm limit so the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 m/s

env_config = MmtEnvConfig(
    state_dim=3,                             # relative EE position [x, y, z]
    state_low=(-STATE_RANGE,) * 3,
    state_high=(STATE_RANGE,) * 3,
    arm_action_dim=3,                        # policy outputs delta-position (xyz) only
    command_mode="position",                 # -> send_position_command() (absolute pose;
                                             #    orientation held at the reset-time value)
    gripper_control="fixed",                 # contact/magnetic grasp; no gripper action
    arm=ARM,
    control_hz=5.0,
    max_traj_length=100,
    # reset(): home the grasp arm to a top-down pose above the pick region via
    # send_motion_planning_command (planner + IK), then release + re-arm the magnet, settle.
    home_ee_pose=None,   # TODO[calibrate]: grasp-arm home pose [x,y,z,rx,ry,rz] (chassis frame).
                         #   Drive the arm to the desired top-down home and read it off the status
                         #   (e.g. via ptr_top_down). None -> homing skipped. Set before hardware.
    arm_gripper_on_reset=True,               # magnetic gripper: release then re-energize (ON) at reset
    gripper_engage_position=0.0,             # magnet ON ~= 0 (virtual-joint min)
    reset_settle_seconds=1.0,
    # Chassis-frame safety box, centered on the gripper tip at each episode start:
    # reset() sets workspace_lo/hi = current_ee_xyz ± workspace_half_extent. A 0.3 m
    # half-extent per axis keeps the arm within reach of its start pose.
    # TODO[mmt-zebase]: set max_force_n before hardware (safety).
    workspace_half_extent=(0.3, 0.3, 0.3),
)


def denormalize_action(env, action) -> dict:
    """POSITION mode: integrate the normalized [-1,1] delta-position action into an
    absolute chassis-frame gripper-tip POSE target, holding orientation fixed at the
    value captured on the last reset() (``env.reset_ee_orientation``). Only xyz is
    commanded; the fixed orientation setpoint stops the tool from re-orienting as it
    translates (a zero angular *velocity* would not — it has no absolute setpoint).

    Per step the tool advances by ``action * MAX_SPEED * (1/control_hz)`` from the
    current pose — the same effective speed as the old velocity twist. Sent via
    zzk_client.send_position_command(); the bare 6-vec pose defaults to the chassis
    frame."""
    a = np.clip(np.asarray(action, np.float32), -1.0, 1.0)               # (3,)
    dt = 1.0 / env.cfg.control_hz
    ee = env.current_ee_pose()                                           # [x,y,z,rx,ry,rz], chassis
    xyz = ee[:3] + a * MAX_SPEED * dt                                    # integrate delta-position
    rpy = env.reset_ee_orientation                                       # hold reset-time orientation
    pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]),
            float(rpy[0]), float(rpy[1]), float(rpy[2])]
    return {f"{env.arm}_arm": pose}


def normalize_action(env, status):
    """Inverse of denormalize_action for SERVER-SIDE interventions: recover the human's
    delta-position action from the actual command the ZZK server applied (the reference
    fed to the admittance controller), mapped back to the policy's [-1,1].

    Reads status["parts_action"][<arm>_arm]["translation"] (the applied linear velocity)
    and divides by MAX_SPEED. Returns None until parts_action is exposed in
    receive_status() (then interventions start recording automatically).
    """
    pa = status.get("parts_action")
    arm_cmd = pa.get(f"{env.arm}_arm") if pa else None
    if not arm_cmd or "translation" not in arm_cmd:
        return None
    v = np.asarray(arm_cmd["translation"], np.float32)[:3]   # applied linear velocity (m/s)
    return np.clip(v / MAX_SPEED, -1.0, 1.0).astype(np.float32)   # (3,) normalized delta-position


def assemble_state(env, structured) -> np.ndarray:
    """Picking state (v1) = tool POSITION relative to the fixed object, in the object
    frame (chassis-aligned). The env clips it to [-STATE_RANGE, STATE_RANGE] per axis.

    F/T is NOT in the policy state here — it is used only by the reward for grasp
    success. (Add pose orientation / gripper / F/T back into the state later if the
    reaching policy needs them.)
    """
    ee_pos = env.pose_feature(structured)[:3]          # chassis_T_gripper_tip position (m)
    return (ee_pos - OBJECT_POSITION).astype(np.float32)  # (3,) -> env clips to state bounds


def make_reward() -> PickSuccessClassifier:
    """Grasp-success reward: vertical F/T (payload weight) gated on gripper-closed.

    Episode success (termination) requires a SUSTAINED grasp: P(success) >= 0.8 for the
    last 5 steps (= 1 s at 5 Hz control) — a momentary force spike does not count.
    """
    return PickSuccessClassifier(
        arm=ARM,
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
