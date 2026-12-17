"""PTRSimEnv -- MuJoCo-backed successor to envs/reach2d_env.py.

Same task contract as the original (gymnasium Env, action = 2D delta in
[-1,1] scaled by max_step, sparse reward on reaching a goal circle,
truncate at max_steps), but:
  * the agent has real mass/shape and moves under an impedance-controlled
    actuator instead of being teleported by direct position assignment;
  * obstacles have real (configurable) shape and contact is resolved by
    MuJoCo's constraint solver instead of axis-separated position rejection;
  * the action is a delta on a virtual SETPOINT, not on the robot's actual
    position -- under contact, actual position can lag/deviate from the
    setpoint, which is the whole point (that deviation IS the compliance).

Frame convention: world frame = body frame for the robot (starts at
identity orientation); positions/velocities below are always in this single
shared 2D world frame, matching reach2d_env.py's convention exactly (no
separate "robot-local" frame to confuse with).
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium.spaces import Box as BoxSpace, Dict as DictSpace
except ImportError as e:
    raise ImportError("PTRSimEnv requires gymnasium.") from e

import mujoco

from config.ptrsim_config import PTRSimConfig
from sims.scene import build_mjcf


class PTRSimEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, config: PTRSimConfig | None = None, *, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or PTRSimConfig()
        self.render_mode = render_mode

        xml = build_mjcf(self.cfg)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self._jx = self.model.joint("robot_x").id
        self._jy = self.model.joint("robot_y").id
        self._jtheta = self.model.joint("robot_theta").id
        self._qx = self.model.jnt_qposadr[self._jx]
        self._qy = self.model.jnt_qposadr[self._jy]
        self._qtheta = self.model.jnt_qposadr[self._jtheta]
        self._vx = self.model.jnt_dofadr[self._jx]
        self._vy = self.model.jnt_dofadr[self._jy]
        self._vtheta = self.model.jnt_dofadr[self._jtheta]

        rot = self.cfg.control_rotation
        force_obs_dim = (0 if not self.cfg.include_force_in_obs else (3 if rot else 2))
        obs_dim = self.cfg.state_dim + force_obs_dim
        self.observation_space = DictSpace(
            {"state": BoxSpace(-np.inf, np.inf, shape=(1, obs_dim), dtype=np.float32)})
        motion_dim = 3 if rot else 2
        force_dim = (motion_dim if self.cfg.action_includes_force else 0)
        self.action_space = BoxSpace(-1.0, 1.0, shape=(motion_dim + force_dim,), dtype=np.float32)
        self._last_force_ext = np.zeros(2, np.float64)
        self._last_torque_ext = 0.0

        self._target = np.zeros(2, np.float32)
        self._target_theta = 0.0
        self._t = 0
        self._renderer: mujoco.Renderer | None = None

        # Admittance filter state (unused, stays zero, when control_mode="impedance").
        self._x_m = np.zeros(2, np.float64)
        self._xdot_m = np.zeros(2, np.float64)
        self._theta_m = 0.0
        self._thetadot_m = 0.0
        self.force_des = np.zeros(2, np.float64)  # F_des; settable per-step by callers (the "full version" hook)
        self.torque_des = 0.0                     # tau_des; same, for the rotational DOF

    # ------------------------------------------------------------------ state helpers
    def _pos(self) -> np.ndarray:
        return np.array([self.data.qpos[self._qx], self.data.qpos[self._qy]], np.float32)

    def _vel(self) -> np.ndarray:
        return np.array([self.data.qvel[self._vx], self.data.qvel[self._vy]], np.float32)

    def _sensed_wrench(self) -> tuple[np.ndarray, float]:
        """External wrench on the robot body (contact + any applied force),
        world frame: (force_xy, torque_z). Requires mj_rnePostConstraint --
        NOT populated by mj_step alone (verified empirically: cfrc_ext
        reads all-zero after mj_step despite an active 32N contact, until
        this is called). cfrc_ext layout is [torque(3), force(3)]; since
        this env is planar, only torque_z (index 2) is ever nonzero by
        construction (no out-of-plane DOF to generate torque_x/torque_y)."""
        mujoco.mj_rnePostConstraint(self.model, self.data)
        rid = self.model.body("robot").id
        wrench = self.data.cfrc_ext[rid]
        return np.array(wrench[3:5], np.float64), float(wrench[2])

    def _theta(self) -> float:
        return float(self.data.qpos[self._qtheta])

    def _omega(self) -> float:
        return float(self.data.qvel[self._vtheta])

    def _obs(self) -> dict:
        pos = self._pos()
        if self.cfg.state_mode == "pos":
            s = pos
        elif self.cfg.state_mode == "pos_vel":
            s = np.concatenate([pos, self._vel()])
        else:  # "pos_vel_theta"
            s = np.concatenate([pos, self._vel(), [self._theta()], [self._omega()]])
        if self.cfg.include_force_in_obs:
            extra = [self._last_torque_ext] if self.cfg.control_rotation else []
            s = np.concatenate([s, self._last_force_ext, extra])
        return {"state": s.reshape(1, -1).astype(np.float32)}

    def _in_goal(self, pos: np.ndarray) -> bool:
        return float(np.linalg.norm(pos - np.asarray(self.cfg.goal_center))) <= self.cfg.goal_radius

    def _set_pose(self, x: float, y: float, theta: float = 0.0):
        self.data.qpos[self._qx] = x
        self.data.qpos[self._qy] = y
        self.data.qpos[self._qtheta] = theta
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _collides_at(self, x: float, y: float) -> bool:
        """Real MuJoCo collision check: place the robot, run mj_forward
        (kinematics + collision detection only, no integration), and see if
        any contact was generated. Honest for ANY shape, since it's the
        same collision system that governs actual dynamics."""
        saved = self.data.qpos.copy(), self.data.qvel.copy()
        self._set_pose(x, y, 0.0)
        collides = self.data.ncon > 0
        self.data.qpos[:], self.data.qvel[:] = saved
        mujoco.mj_forward(self.model, self.data)
        return collides

    def _sample_start(self, rng: np.random.Generator) -> np.ndarray:
        b = self.cfg.bounds
        for _ in range(1000):
            xlo, xhi, ylo, yhi = self.cfg.init_regions[rng.integers(len(self.cfg.init_regions))]
            pos = np.array([rng.uniform(max(xlo, -b), min(xhi, b)),
                            rng.uniform(max(ylo, -b), min(yhi, b))], np.float32)
            if not self._collides_at(*pos) and not self._in_goal(pos):
                return pos
        return pos

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        pos = self._sample_start(self.np_random)
        self._set_pose(*pos, 0.0)
        self._target = pos.copy()
        self._target_theta = 0.0
        self.data.ctrl[0] = self._target[0]
        self.data.ctrl[1] = self._target[1]
        if self.cfg.control_rotation:
            self.data.ctrl[2] = 0.0
        self._t = 0
        self._x_m[:] = 0.0
        self._xdot_m[:] = 0.0
        self._theta_m = 0.0
        self._thetadot_m = 0.0
        self._last_force_ext[:] = 0.0
        self._last_torque_ext = 0.0
        self.force_des[:] = 0.0
        self.torque_des = 0.0
        return self._obs(), {}

    def step(self, action: np.ndarray):
        rot = self.cfg.control_rotation
        motion_dim = 3 if rot else 2
        action = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        motion_action = action[:motion_dim]
        if self.cfg.action_includes_force:
            # Force/torque reference is an instantaneous command, not an
            # accumulated delta (unlike the motion setpoint) -- it's
            # re-specified fresh every step, matching how a desired contact
            # wrench is naturally expressed (no physical meaning to
            # "accumulating" force).
            force_action = action[motion_dim:motion_dim + motion_dim]
            self.force_des = np.asarray(force_action[:2], np.float64) * self.cfg.max_commanded_force
            if rot:
                self.torque_des = float(force_action[2]) * self.cfg.max_commanded_torque

        delta = motion_action[:2] * self.cfg.max_step
        if self.cfg.action_noise > 0:
            delta = delta + self.np_random.normal(0, self.cfg.action_noise, size=2).astype(np.float32)
        b = self.cfg.bounds
        self._target = np.clip(self._target + delta, -b, b)
        if rot:
            self._target_theta += float(motion_action[2]) * self.cfg.max_step_rot

        # Wrench sensed from the END of the PREVIOUS step -- one control-step
        # delayed, same as a real sense->compute->command admittance loop.
        # Always computed (not just under admittance) so info[...] is
        # accurate for either mode -- it's cheap (one extra RNE pass).
        force_ext, torque_ext = self._sensed_wrench()
        if self.cfg.control_mode == "admittance":
            m = np.asarray(self.cfg.admittance_mass, np.float64)
            bdamp = np.asarray(self.cfg.admittance_damping, np.float64)
            k = np.asarray(self.cfg.admittance_stiffness, np.float64)
            dt_ctrl = self.cfg.substeps * self.cfg.timestep
            xddot_m = (force_ext - self.force_des - bdamp * self._xdot_m - k * self._x_m) / m
            self._xdot_m = self._xdot_m + xddot_m * dt_ctrl
            self._x_m = self._x_m + self._xdot_m * dt_ctrl
            self.data.ctrl[0] = self._target[0] + self._x_m[0]
            self.data.ctrl[1] = self._target[1] + self._x_m[1]
            if rot:
                J, Bd, Kd = (self.cfg.admittance_inertia_rot, self.cfg.admittance_damping_rot,
                            self.cfg.admittance_stiffness_rot)
                thetaddot_m = (torque_ext - self.torque_des - Bd * self._thetadot_m - Kd * self._theta_m) / J
                self._thetadot_m += thetaddot_m * dt_ctrl
                self._theta_m += self._thetadot_m * dt_ctrl
                self.data.ctrl[2] = self._target_theta + self._theta_m
        else:
            self.data.ctrl[0] = self._target[0]
            self.data.ctrl[1] = self._target[1]
            if rot:
                self.data.ctrl[2] = self._target_theta

        for _ in range(self.cfg.substeps):
            mujoco.mj_step(self.model, self.data)

        # Fresh sense AFTER stepping, for the observation/info -- distinct from
        # the pre-step wrench used above to drive this step's ctrl.
        self._last_force_ext, self._last_torque_ext = self._sensed_wrench()

        pos = self._pos()
        reached = self._in_goal(pos)
        if self.cfg.dense:
            reward = -float(np.linalg.norm(pos - np.asarray(self.cfg.goal_center)))
        else:
            reward = 1.0 if reached else 0.0
        reward -= self.cfg.step_penalty

        self._t += 1
        terminated = bool(reached)
        truncated = self._t >= self.cfg.max_steps
        info = {"is_success": reached, "target": self._target.copy(), "n_contacts": int(self.data.ncon),
               "force_ext": force_ext.copy(), "x_m": self._x_m.copy(),
               "torque_ext": torque_ext, "theta_m": self._theta_m}
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ rendering (offscreen, no display needed)
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=480)
        cam = self.model.camera("topdown").id if self.model.ncam > 0 else -1
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------- demonstration collection (parity with reach2d_env.py)
    @staticmethod
    def _demo_transition(obs, action, next_obs, reward, terminated):
        return dict(observations=obs, actions=np.asarray(action, np.float32),
                   next_observations=next_obs, rewards=float(reward),
                   masks=1.0 - float(terminated), dones=bool(terminated))

    def _scripted_episode(self, goal, noise, rng):
        """Proportional controller driving the SETPOINT toward the goal;
        the actual trajectory this produces is now shaped by real impedance
        dynamics + contact, not a scripted kinematic straight line."""
        obs, _ = self.reset()
        transitions, reached = [], False
        while True:
            pos = obs["state"][0][:2]
            d = np.asarray(goal, np.float32) - pos
            n = np.linalg.norm(d)
            action = d / n if n > 1e-6 else np.zeros(2, np.float32)
            action = np.clip(action + rng.normal(0, noise, 2), -1, 1).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = self.step(action)
            transitions.append(self._demo_transition(obs, action, next_obs, reward, terminated))
            obs = next_obs
            if terminated:
                reached = True
                break
            if truncated:
                break
        return transitions, reached

    def collect_demos(self, n_demos: int, *, goal=None, noise: float = 0.1,
                      rng=None, verbose: bool = True) -> list[dict]:
        goal = np.asarray(goal if goal is not None else self.cfg.goal_center, np.float32)
        rng = rng if rng is not None else np.random.default_rng(0)
        demos, kept, attempts = [], 0, 0
        while kept < n_demos:
            attempts += 1
            transitions, reached = self._scripted_episode(goal, noise, rng)
            if reached:
                demos.extend(transitions)
                kept += 1
            elif attempts > n_demos * 20:
                if verbose:
                    print("Too many failed attempts; check goal reachability from init_regions.")
                break
        if verbose:
            print(f"collected {kept} demos ({len(demos)} transitions)")
        return demos
