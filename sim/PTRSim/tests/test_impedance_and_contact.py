import numpy as np
import mujoco

from config.ptrsim_config import PTRSimConfig, ObstacleSpec, rect_obstacle
from sims.shapes import Circle, Box
from envs.ptrsim_env import PTRSimEnv


def test_impedance_step_response_settles_without_blowup():
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[], max_step=0.3)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    env.step([1.0, 0.0])
    positions = []
    for _ in range(40):
        obs, *_ = env.step([0.0, 0.0])
        positions.append(obs["state"][0][0])
    target = float(env._target[0])
    assert np.isfinite(positions).all()
    assert abs(positions[-1] - target) < 1e-4, "should settle to the commanded setpoint"
    assert max(positions) - target < 0.02, "overshoot should be small relative to a 0.3 m step"


def _robot_contact_dist_and_force(env):
    robot_gid = env.model.geom("robot_geom").id
    dists, forces = [], []
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        if c.geom1 == robot_gid or c.geom2 == robot_gid:
            dists.append(c.dist)
            f6 = np.zeros(6)
            mujoco.mj_contactForce(env.model, env.data, i, f6)
            forces.append(abs(f6[0]))
    return dists, forces


def test_contact_bounded_penetration_no_tunneling():
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    xs, all_dists, all_forces = [], [], []
    for _ in range(60):
        obs, *_ = env.step([1.0, 0.0])
        xs.append(obs["state"][0][0])
        d, f = _robot_contact_dist_and_force(env)
        all_dists += d
        all_forces += f

    xs = np.array(xs)
    assert np.isfinite(xs).all(), "solver diverged (non-finite position)"
    assert xs.max() < 0.46, "robot tunneled through the wall's far face"
    assert xs[-1] < 0.21, "robot should stop near the wall's near face (0.25 - robot radius 0.05)"
    assert all_dists, "expected at least one active contact"
    assert min(all_dists) > -0.01, f"penetration too deep: {min(all_dists):.5f} m"
    assert all(np.isfinite(all_forces)), "contact force went non-finite"

    # Steady-state force balance: F_contact ~= kp * (target - x) once velocity ~ 0.
    steady_force = all_forces[-1]
    expected = cfg.impedance_kp * (float(env._target[0]) - xs[-1])
    assert abs(steady_force - expected) / expected < 0.02, (
        f"steady contact force {steady_force:.3f} should match actuator spring force "
        f"{expected:.3f} within 2% (force-balance consistency check)")


def test_frictionless_circle_has_no_contact_torque_but_box_does():
    def run(shape, friction):
        pillar = ObstacleSpec(Circle(radius=0.02), pose=(0.25, 0.03, 0.0), name="pillar")
        cfg = PTRSimConfig(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[pillar],
                                  max_step=0.05, robot_shape=shape, state_mode="pos_vel_theta",
                                  contact_friction=friction)
        env = PTRSimEnv(cfg)
        env.reset(seed=0)
        max_omega = 0.0
        for _ in range(50):
            obs, *_ = env.step([1.0, 0.0])
            max_omega = max(max_omega, abs(obs["state"][0][5]))
        return max_omega

    circle_omega = run(Circle(radius=0.05), friction=(0.0, 0.0, 0.0))
    box_omega = run(Box(half_x=0.05, half_y=0.05), friction=(0.0, 0.0, 0.0))
    assert circle_omega < 1e-3, "a frictionless circle's contact normal always passes through its center"
    assert box_omega > 1.0, "an off-center flat-face contact must produce real torque"


def test_reset_start_is_always_collision_free():
    obstacle = rect_obstacle((-0.3, 0.3, -0.3, 0.3), name="block")
    cfg = PTRSimConfig(obstacles=[obstacle])
    env = PTRSimEnv(cfg)
    for seed in range(20):
        env.reset(seed=seed)
        assert not env._collides_at(*env._pos()), f"seed {seed} started inside the obstacle"
