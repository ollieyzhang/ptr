#!/usr/bin/env python3
"""ReachEnv — MmtOnlineRlEnv specialized for the fixed-goal 3D reach task
(loopback full-stack validation).

Merges what used to be ``config/reach_config.py`` (env config values,
``assemble_state``, ``denormalize_action``, ``normalize_action``, ``make_reward``,
``hyperparams``, ``demo_paths``) directly into this task-specific subclass, per
``MmtOnlineRlEnv``'s "task extension interface": ``reset()``/``step()`` are copied
verbatim from the base class (which now raises ``NotImplementedError`` for both --
see its class docstring) -- reach needs no behavioral difference from the base's
default, it just NAMES that explicitly instead of inheriting it silently.

Why this task exists: ``PickEnv``'s reward is force/gripper based and reads ~0 in
the kinematic mmt_zebase loopback sim (no contact physics) -- it validates plumbing,
not learning. ``GoalRegionReward`` (Euclidean distance to a fixed point) is exactly as
meaningful in loopback as on real hardware, so this task is what
``tests/4test_onlinerl_loop.py`` uses to verify the full env<->hil-serl stack actually
learns, before ever pointing training at the real pick task. See ``docs/rl_env.md``.

State: relative EE position only (pose − goal), no twist/gripper/F-T. Fixed gripper
(nothing to grasp) -> arm-only 6-DoF action space collapsed to 3D translation, plain SAC.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from src.ptr.config.robot_config import TELEOP_MAX_TRANSLATION_VELOCITY
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.rewards.reach.goal_region_reward import GoalRegionReward

# active_command_source / executed_parts_reference_motions[i]["source"] enum, per
# zzk_api_client.py::_extract_executed_parts_reference_motions (0=unknown, 1=policy).
TELEOP_SOURCE = 2

# Fixed goal position in the chassis frame (world-fixed too, since reset_base_arm
# homes the base to the same site frame every episode and random_base_reset is OFF
# below -- see GoalRegionReward's docstring for the frame-fixedness assumption).
# At max_speed=0.125 m/s and 5 Hz (max_traj_length=100), the straight-line distance
# here (~0.17m) takes ~1.4s at full speed -- comfortable margin within the episode.
GOAL_POSITION = np.array([0.65, 0.2, 0.9], dtype=np.float32)
GOAL_RADIUS = 0.025   # meters — distance at which the goal counts as reached

# Reachable box around the goal (meters, per axis): the policy is assumed to start
# within this range of the goal, and the state is clipped to it by the env.
STATE_RANGE = 0.2

# Maximal end-effector speed (m/s, per axis) the normalized [-1,1] action maps to.
# Use the SpaceMouse teleop arm limit so the policy's authority matches teleop/demos.
MAX_SPEED = TELEOP_MAX_TRANSLATION_VELOCITY   # 0.125 * 0.2 = 0.025 m/s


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


class ReachEnv(MmtOnlineRlEnv):
    """Fixed-goal 3D reach task, self-contained (env config + reward + state/action
    assembly all in one place -- see module docstring)."""

    # RL hyperparameters — override the training script's built-in flag defaults;
    # explicit CLI flags still win. (hil-serl DefaultTrainingConfig values, tuned.)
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
    # Exposed as a class attr (not just a module constant) so callers that only have
    # the class -- e.g. tests/_common.py::print_env_setup(env, task) -- can read it
    # via getattr(task, "MAX_SPEED", None).
    MAX_SPEED = MAX_SPEED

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
    ):
        config = MmtEnvConfig(
            state_dim=3,                             # relative EE position [x, y, z]
            state_low=(-STATE_RANGE,) * 3,
            state_high=(STATE_RANGE,) * 3,
            arm_action_dim=3,                        # policy outputs 3D translation -> linear velocity (xyz)
            command_mode="velocity",                 # no contact expected for a pure reach
            gripper_control="fixed",                 # nothing to grasp; no gripper action
            arm=arm,
            control_hz=5.0,
            max_traj_length=100,
            # Reset target -- explicit (not just inherited defaults): pick_init
            # (mobile base) + ptr_top_down (arm/lift), same frames as PickEnv
            # (this task reuses PickEnv's proven reachable start region -- see
            # GOAL_POSITION's docstring). reset_posture_name/
            # reset_base_pose_named_frame are read by BOTH reset_base_arm() (the
            # ONE-TIME full base+arm home -- see reset_base_to_start()) and
            # move_to_posture() (the lighter, arm-only PER-EPISODE reset -- see
            # _reset_robot(); it only reads reset_posture_name, since it never
            # touches the base).
            reset_posture_name="ptr_top_down",
            reset_base_pose_named_frame="pick_init",
            arm_gripper_on_reset=False,               # nothing to grasp/release for a reach task
            reset_settle_seconds=1.0,
            # online_rl_reset_wait_seconds left at MmtEnvConfig's own default (25s) --
            # reset_base_to_start()'s ONE-TIME base+arm home reads it; speed doesn't
            # matter there, but it must floor at 25s to actually let the base finish
            # driving (see that field's docstring).
            posture_move_wait_seconds=5.0,             # wait for the arm to reach its reset
                                                       # posture via move_to_posture() each
                                                       # episode -- much quicker than a full
                                                       # reset_base_arm() (no base motion).
            # Chassis-frame safety box, centered on the gripper tip at each episode start. Must
            # be large enough to contain GOAL_POSITION relative to the reset pose, or the safety
            # latch trips before the policy ever reaches the goal.
            workspace_half_extent=(0.3, 0.3, 0.3),
            # random_base_reset stays OFF (default False): GOAL_POSITION is a fixed point in the
            # chassis frame, which is only fixed in the WORLD if the base returns to the exact
            # same home pose every episode (no post-homing jitter). See GoalRegionReward's docstring.
            # Lets an operator touch resume_signal_path mid-episode to clear the safety latch
            # (see MmtOnlineRlEnv._maybe_resume_from_expert) -- passed through from the CLI.
            resume_signal_path=resume_signal_path,
            # Live reward viz (see envs/mmt_online_rl_env.py + rewards/reward_ipc.py +
            # tests/reward_viewer_while_learning.py) -- ON by default: watching the
            # reward while training runs is cheap (never blocks the control loop) and
            # useful by default, not something to opt into per run.
            render_reward=render_reward,
        )
        logging.info("[ReachEnv] GOAL_POSITION (chassis frame, fixed) = %s m, GOAL_RADIUS = %s m",
                     GOAL_POSITION.tolist(), GOAL_RADIUS)
        super().__init__(
            config, fake_env=fake_env,
            reward_fn=GoalRegionReward(arm=arm, goal_position=GOAL_POSITION, goal_radius=GOAL_RADIUS),
            state_fn=assemble_state, action_fn=denormalize_action, intervene_fn=normalize_action,
            zzk_api_client_path=zzk_api_client_path,
            robot_hostname=robot_hostname, robot_port=robot_port,
            enable_compliance=enable_compliance,
        )

    def _reset_robot(self) -> None:
        """REACH-SPECIFIC PER-EPISODE reset, overriding MmtOnlineRlEnv's default --
        ARM-ONLY (the mobile base is fixed for the whole run once positioned --
        see reset_base_to_start(), called ONCE before training starts, NOT from
        here): move to cfg.reset_posture_name via the lighter move_to_posture()
        (not the full reset_base_arm() -- no base motion needed since the base
        already stays put), then randomize, then settle. Mirrors PickEnv's
        identical reasoning (this task shares PickEnv's reset frames -- see
        __init__'s comment).
        """
        cfg = self.cfg
        self.move_to_posture(
            cfg.reset_posture_name, velocity_fraction=cfg.reset_velocity_fraction,
            acceleration_fraction=cfg.reset_acceleration_fraction)
        self._randomize_base()
        time.sleep(max(0.0, cfg.reset_settle_seconds))

    def reset_base_to_start(self) -> None:
        """ONE-TIME setup: position the mobile base + arm before starting the
        online RL loop -- NOT part of the per-episode reset() cycle (see
        _reset_robot(), which is arm-only and keeps the base fixed, using the
        lighter move_to_posture() instead). Call this exactly once, before
        training starts (or whenever the base needs repositioning from
        scratch) -- calling it again mid-run would just needlessly redrive the
        base.

        A single full base+arm move to cfg.reset_base_pose_named_frame
        (pick_init) + cfg.reset_posture_name (ptr_top_down) via
        reset_base_arm() -- same single-stage shape as PickEnv's identical
        method (pick_init doesn't need a separate coarse-approach frame).
        Bracketed by the charger unplug/replug gates -- see
        MmtOnlineRlEnv._confirm_charger_unplugged()/_remind_charger_replugged().
        """
        self._confirm_charger_unplugged()
        self.reset_base_arm(reset_base=True, reset_arm=True)
        self._remind_charger_replugged()

    # reset()/step() copied verbatim from MmtOnlineRlEnv (see its class docstring --
    # both raise NotImplementedError there now; every task names its own explicitly).
    # The ONLY change from the base's version: super().reset(seed=seed) ->
    # self._gym_reset_seed(seed) (see that method's docstring for why).
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Return (obs, info) for a new episode.

        On hardware (``not fake_env``) this homes the arm to a repeatable posture
        and settles BEFORE the first read, so a force-based reward's baseline starts
        near zero. See :meth:`_reset_robot`.
        """
        self._gym_reset_seed(seed)
        self._t = 0
        self._prev_pose = None   # first step's twist is 0, then diffs against this
        if self._expert_control:
            logging.info("Safety latch cleared on reset — policy resumes next episode.")
        self._expert_control = False   # clear the safety latch for the new episode
        if not self.fake_env:
            self._reset_robot()

        # Poll the status FIRST (sets self._status, the raw reward input), but do NOT
        # build the flat state yet -- reset_ee_orientation/reset_ee_position and
        # reward_fn.reset() must update from this fresh status BEFORE state assembly,
        # since assemble_state reads the reach goal relative to the episode-start pose.
        structured = self._poll_status()

        if not self.fake_env:
            self._reset_ee_orientation = (
                self.current_ee_pose()[3:self.cfg.pose_dim].astype(np.float32))
            self._reset_ee_position = self.current_ee_pose()[:3].astype(np.float32)
            if self.cfg.workspace_half_extent is not None:
                self._set_relative_workspace()   # box = current EE xyz ± half_extent
        if self.reward_fn is not None and self._status is not None:
            self.reward_fn.reset(self._status)   # captures the F/T baseline post-settle

        flat = self.observation_space.sample() if self.fake_env else {
            "state": self._assemble_state(structured)}
        return flat, {}

    def step(self, action: np.ndarray):
        """Apply one normalized action; return (obs, reward, terminated, truncated, info)."""
        step_start = time.time()
        action = np.asarray(action, dtype=np.float32)

        twist = self._augment_twist(self._action_fn(self, action))
        command = self._twist_to_command(twist)
        if not self.fake_env:
            self._send_action(command, self._obs_timestamp, self.tcp)
        self._sleep_to_control_rate(step_start)

        flat = self._read_observation()

        reward = self.reward(self._status, command)
        terminated = self._compute_terminated(self._status)
        self._t += 1
        truncated = self._t >= self.cfg.max_traj_length

        info: dict = {}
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
