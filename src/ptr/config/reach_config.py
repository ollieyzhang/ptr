"""Task config for a fixed-goal 3D reach task (loopback full-stack validation).

Loaded by ``src/ptr/training/mmt_online_rl.py`` via ``--task reach`` (dynamic import
of this module — no registry). Exposes the task contract:
``env_config``, ``make_reward()``, ``hyperparams``, ``demo_paths``.

Why this task exists: ``pick_config``'s reward is force/gripper based and reads ~0 in
the kinematic mmt_zebase loopback sim (no contact physics) — it validates plumbing,
not learning. ``GoalRegionReward`` (Euclidean distance to a fixed point) is exactly as
meaningful in loopback as on real hardware, so this task is what
``test_onlinerl_loop.py`` uses to verify the full env<->hil-serl stack actually learns,
before ever pointing training at the real pick task. See ``docs/rl_env.md``.

State (per MmtEnvConfig): relative EE position only (pose − goal), no twist/gripper/F-T
— same shape as ``pick_config``. Fixed gripper (nothing to grasp) -> arm-only 6-DoF
action space collapsed to 3D translation, plain SAC.
"""
from __future__ import annotations

import numpy as np

from src.ptr.config.robot_config import TELEOP_MAX_TRANSLATION_VELOCITY
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig
from src.ptr.rewards.goal_region_reward import GoalRegionReward

ARM = "right"

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Fixed goal position in the chassis frame (world-fixed too, since reset_base_arm
# homes the base to the same site frame every episode and random_base_reset is OFF
# below -- see GoalRegionReward's docstring for the frame-fixedness assumption).
# TODO: verify this is actually reachable from cfg.reset_posture_name's arm pose
# (drive there once and read chassis_T_<arm>_gripper_tip off the status).
# At max_speed=0.125 m/s and 5 Hz (max_traj_length=50 -> 10s/episode), the straight-line
# distance here (~0.17m) takes ~1.4s at full speed -- ~7x margin within the episode.
GOAL_POSITION = np.array([0.65, 0.2, 0.9], dtype=np.float32)
GOAL_RADIUS = 0.025   # meters — distance at which the goal counts as reached

print(f"[reach_config] GOAL_POSITION (chassis frame, fixed) = {GOAL_POSITION.tolist()} m, "
      f"GOAL_RADIUS = {GOAL_RADIUS} m")

# Reachable box around the goal (meters, per axis): the policy is assumed to start
# within this range of the goal, and the state is clipped to it by the env.
STATE_RANGE = 0.2

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action maps to.
# Use the SpaceMouse teleop arm limit so the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 * 0.5 = 0.0625 m/s

env_config = MmtEnvConfig(
    state_dim=3,                             # relative EE position [x, y, z]
    state_low=(-STATE_RANGE,) * 3,
    state_high=(STATE_RANGE,) * 3,
    arm_action_dim=3,                        # policy outputs 3D translation -> linear velocity (xyz)
    command_mode="velocity",                 # no contact expected for a pure reach -> the
                                             # simpler/stiffer position path is fine (switch to
                                             # "velocity" for compliance parity with pick).
    gripper_control="fixed",                 # nothing to grasp; no gripper action
    arm=ARM,
    control_hz=5.0,
    max_traj_length=100,
    arm_gripper_on_reset=False,               # nothing to grasp/release for a reach task
    reset_settle_seconds=1.0,
    online_rl_reset_wait_seconds=5.0,          # wait for the base to home and the arm to reach its reset pose before starting the episode
    # Chassis-frame safety box, centered on the gripper tip at each episode start. Must
    # be large enough to contain GOAL_POSITION relative to the reset pose, or the safety
    # latch trips before the policy ever reaches the goal — verify this first.
    workspace_half_extent=(0.3, 0.3, 0.3),
    # random_base_reset stays OFF (default False): GOAL_POSITION is a fixed point in the
    # chassis frame, which is only fixed in the WORLD if the base returns to the exact
    # same home pose every episode (no post-homing jitter). See GoalRegionReward's
    # docstring.
)


def denormalize_action(env, action) -> np.ndarray:
    """Map the normalized policy action [-1,1] to a physical end-effector TWIST
    (linear velocity, m/s) over the dims the policy controls — here the 3 translation
    axes. This is MODE-AGNOSTIC: the env augments it to a full 6-DoF twist (zero
    angular velocity, so the tool does not spin), then either sends it straight as a
    twist (velocity mode -> admittance/compliant control) or integrates it to an
    absolute pose (position mode).

    Returns the (arm_action_dim,) linear-velocity vector; the tool moves at
    ``action * MAX_SPEED`` m/s (i.e. ``action * MAX_SPEED / control_hz`` per tick).
    """
    return (np.clip(np.asarray(action, np.float32), -1.0, 1.0) * MAX_SPEED).astype(np.float32)


def normalize_action(env, status):
    """Inverse of denormalize_action for SERVER-SIDE interventions: recover the human's
    linear-velocity action from the ZZK server's executed-action feedback, mapped back
    to the policy's [-1,1].

    Reads status["executed_parts_reference_motions"] — a ring buffer, oldest first, of
    samples each tagged with a "source" (TELEOP_SOURCE for teleop) and, per part, an
    applied "chassis_V_tcp" twist when velocity_command_valid. Averages the linear part
    of chassis_V_tcp over the teleop-sourced samples for this arm since the last
    observation. Returns None if no teleop-sourced sample with a valid velocity command
    is present (no intervention this step).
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
    """Reach state = tool POSITION relative to the fixed goal, in the chassis frame.
    The env clips it to [-STATE_RANGE, STATE_RANGE] per axis."""
    ee_pos = env.pose_feature(structured)[:3]          # chassis_T_gripper_tip position (m)
    return (ee_pos - GOAL_POSITION).astype(np.float32)  # (3,) -> env clips to state bounds


def make_reward() -> GoalRegionReward:
    """Reach-success reward: distance from the grasp arm's gripper tip to GOAL_POSITION.

    Reads ``env_config.arm``, NOT the module constant ``ARM`` -- ``build_env``
    (``_common.py``) overrides ``env_config.arm`` from the CLI/robots.yaml profile
    BEFORE calling this (e.g. ``--robot loopback`` resolves to "left", not this
    module's default "right"). Reading ``ARM`` directly here would build a reward
    that measures the wrong arm's position while the env actually moves the
    resolved one (same bug fixed in ``pick_config.py::make_reward``).
    """
    return GoalRegionReward(arm=env_config.arm, goal_position=GOAL_POSITION, goal_radius=GOAL_RADIUS)


# RL hyperparameters — override the training script's built-in flag defaults;
# explicit CLI flags still win. (hil-serl DefaultTrainingConfig values.)
hyperparams = dict(
    batch_size=256,
    cta_ratio=10,
    training_starts=1500,
    steps_per_update=50,
    max_steps=15_000,
    critic_ensemble_size=10,
)

# Pickled demo transitions for the demo buffer (fill after teleop demo collection).
demo_paths: tuple[str, ...] = ()
