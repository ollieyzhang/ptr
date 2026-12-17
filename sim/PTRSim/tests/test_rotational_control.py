import numpy as np

from config.ptrsim_config import PTRSimConfig, ObstacleSpec
from sims.shapes import Box
from envs.ptrsim_env import PTRSimEnv


def test_control_rotation_default_off_is_unaffected():
    cfg = PTRSimConfig()
    assert cfg.control_rotation is False
    env = PTRSimEnv(cfg)
    assert env.action_space.shape == (2,)  # no rotational actuator, no extra action dim


def test_rotational_impedance_step_response_settles():
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], control_rotation=True,
                              max_step_rot=0.3, state_mode="pos_vel_theta")
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    env.step([0.0, 0.0, 1.0])
    thetas = []
    for _ in range(60):
        obs, *_ = env.step([0.0, 0.0, 0.0])
        thetas.append(obs["state"][0][4])
    assert np.isfinite(thetas).all()
    assert abs(thetas[-1] - env._target_theta) < 0.005


def _corridor_obstacles():
    wall1 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, -0.08, 0.0), name="w1")
    wall2 = ObstacleSpec(Box(half_x=0.15, half_y=0.02), pose=(0.3, 0.08, 0.0), name="w2")
    endwall = ObstacleSpec(Box(half_x=0.03, half_y=0.1), pose=(0.42, 0.0, 0.0), name="end")
    return [wall1, wall2, endwall]


def test_rotational_admittance_ode_replay_matches_exactly():
    """Regression guard for the exact bug found while building this: with
    a badly-scaled K_d_rot, torque/K_d_rot blows up to hundreds of radians
    before ever reaching equilibrium. This test doesn't assume equilibrium
    (a box catching a wall corner is a fast, evolving transient, not a
    settled state) -- it independently re-integrates the SAME discrete ODE
    from the recorded torque trace and requires an exact match, which
    verifies the integration itself regardless of scenario dynamics."""
    half_wall = ObstacleSpec(Box(half_x=0.1, half_y=0.25), pose=(0.35, -0.25, 0.0), name="half_wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[half_wall], max_step=0.05,
                              robot_shape=Box(half_x=0.05, half_y=0.05), control_mode="admittance",
                              control_rotation=True, contact_friction=(0.0, 0.0, 0.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    torques, theta_ms = [], []
    for _ in range(60):
        obs, *_, info = env.step([1.0, 0.0, 0.0])
        torques.append(info["torque_ext"])
        theta_ms.append(info["theta_m"])

    J, B, K = cfg.admittance_inertia_rot, cfg.admittance_damping_rot, cfg.admittance_stiffness_rot
    dt = cfg.substeps * cfg.timestep
    theta_m_ref, thetadot_m_ref = 0.0, 0.0
    for tau, theta_m_env in zip(torques, theta_ms):
        thetaddot_m = (tau - B * thetadot_m_ref - K * theta_m_ref) / J
        thetadot_m_ref += thetaddot_m * dt
        theta_m_ref += thetadot_m_ref * dt
        assert abs(theta_m_ref - theta_m_env) < 1e-9
    assert np.isfinite(theta_ms).all(), "must not diverge, even mid-transient"


def test_rotational_hybrid_torque_integrator_beats_proportional():
    tau_des = 0.006

    def run(K_d_rot, n_steps=100):
        cfg = PTRSimConfig(
            init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=_corridor_obstacles(), max_step=0.05,
            robot_shape=Box(half_x=0.05, half_y=0.05), control_mode="admittance", control_rotation=True,
            action_includes_force=True, max_commanded_torque=0.02, contact_friction=(0.0, 0.0, 0.0),
            admittance_stiffness_rot=K_d_rot)
        env = PTRSimEnv(cfg)
        env.reset(seed=0)
        info = None
        for t in range(n_steps):
            dx = 1.0 if t < 25 else 0.0
            tau_norm = (tau_des / cfg.max_commanded_torque) if t >= 25 else 0.0
            obs, *_, info = env.step([dx, 0.0, 0.0, 0.0, 0.0, tau_norm])
        return info["torque_ext"]

    final_p = run(K_d_rot=2.0)
    final_i = run(K_d_rot=0.0)
    assert np.isfinite([final_p, final_i]).all()
    assert abs(final_i - tau_des) < abs(final_p - tau_des), (
        "integral action (K_d_rot=0) should track tau_des better than proportional-only")


def test_action_and_obs_dims_with_rotation_and_hybrid_force():
    cfg = PTRSimConfig(control_mode="admittance", control_rotation=True,
                              action_includes_force=True, include_force_in_obs=True,
                              state_mode="pos_vel_theta")
    env = PTRSimEnv(cfg)
    assert env.action_space.shape == (6,)  # dx,dy,dtheta, Fx_des,Fy_des,tau_des
    obs, _ = env.reset(seed=0)
    assert obs["state"].shape == (1, 9)  # pos_vel_theta (6) + force_xy (2) + torque_z (1)
