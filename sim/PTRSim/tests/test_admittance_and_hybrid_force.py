import numpy as np

from config.ptrsim_config import PTRSimConfig, rect_obstacle
from envs.ptrsim_env import PTRSimEnv


def _wall_cfg(**overrides):
    obstacle = rect_obstacle((0.25, 0.45, -0.5, 0.5), name="wall")
    defaults = dict(init_regions=[(0.0, 0.0, 0.0, 0.0)], obstacles=[obstacle], max_step=0.05,
                   control_mode="admittance")
    defaults.update(overrides)
    return PTRSimConfig(**defaults)


def test_admittance_steady_state_matches_closed_form():
    """K_d*x_m == F_ext - F_des at steady state (F_des=0 here) -- the
    admittance filter's own equilibrium, independent of the self-consistent
    contact equilibrium it's embedded in."""
    cfg = _wall_cfg(admittance_stiffness=(20.0, 20.0), admittance_damping=(20.0, 20.0),
                    admittance_mass=(1.0, 1.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    for _ in range(80):
        obs, *_, info = env.step([1.0, 0.0])
    predicted_xm = info["force_ext"][0] / cfg.admittance_stiffness[0]
    assert abs(info["x_m"][0] - predicted_xm) / abs(predicted_xm) < 0.01


def test_admittance_does_not_tunnel_or_diverge():
    cfg = _wall_cfg()
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    xs = []
    for _ in range(60):
        obs, *_ = env.step([1.0, 0.0])
        xs.append(obs["state"][0][0])
    assert np.isfinite(xs).all()
    assert max(xs) < 0.46


def test_hybrid_force_control_pure_integrator_tracks_exactly():
    """K_d=0 removes the restoring spring, turning the admittance law into
    a pure integrator on the force error -- verified to drive F_ext to
    F_des essentially exactly (unlike K_d>0, which leaves a real offset)."""
    F_des = -10.0
    cfg = _wall_cfg(action_includes_force=True, max_commanded_force=20.0,
                    admittance_stiffness=(0.0, 0.0), admittance_damping=(20.0, 20.0),
                    admittance_mass=(1.0, 1.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    for t in range(150):
        dx = 1.0 if t < 20 else 0.0
        obs, *_, info = env.step([dx, 0.0, F_des / cfg.max_commanded_force, 0.0])
    assert abs(info["force_ext"][0] - F_des) < 0.1


def test_hybrid_force_control_proportional_leaves_offset():
    F_des = -10.0
    cfg = _wall_cfg(action_includes_force=True, max_commanded_force=20.0,
                    admittance_stiffness=(20.0, 20.0), admittance_damping=(20.0, 20.0),
                    admittance_mass=(1.0, 1.0))
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    for t in range(150):
        dx = 1.0 if t < 20 else 0.0
        obs, *_, info = env.step([dx, 0.0, F_des / cfg.max_commanded_force, 0.0])
    assert abs(info["force_ext"][0] - F_des) > 1.0, "K_d>0 should leave a real, non-negligible offset"


def test_action_space_and_obs_space_expand_correctly():
    cfg = PTRSimConfig(control_mode="admittance", action_includes_force=True,
                              include_force_in_obs=True, state_mode="pos_vel")
    env = PTRSimEnv(cfg)
    assert env.action_space.shape == (4,)
    obs, _ = env.reset(seed=0)
    assert obs["state"].shape == (1, 6)  # pos_vel (4) + force (2)


def test_impedance_mode_unaffected_by_admittance_additions():
    """Regression guard: adding admittance/hybrid-force plumbing must not
    change default (impedance-mode) behavior at all."""
    cfg = PTRSimConfig()  # all defaults -> control_mode="impedance"
    assert cfg.action_includes_force is False
    env = PTRSimEnv(cfg)
    assert env.action_space.shape == (2,)
