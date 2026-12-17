import numpy as np

from config.ptrsim_config import PTRSimConfig
from envs.ptrsim_env import PTRSimEnv


def test_scripted_demos_reach_goal_with_no_obstacles():
    """Parity sanity check against reach2d_env.py's collect_demos: with no
    obstacles, a proportional controller aimed at the goal should reliably
    reach it (this now runs through real impedance + contact dynamics
    instead of kinematic teleport, so it's a genuine behavioral check, not
    just an API check)."""
    cfg = PTRSimConfig(init_regions=[(-1.0, -0.3, -1.0, -0.3)], max_steps=300)
    env = PTRSimEnv(cfg)
    demos = env.collect_demos(5, noise=0.05, rng=np.random.default_rng(0), verbose=False)
    assert len(demos) > 0
    # Every kept demo's last transition must be a real termination (goal reached).
    dones = [t["dones"] for t in demos]
    assert sum(dones) == 5, "collect_demos should only keep goal-reaching episodes"


def test_observation_matches_configured_state_dim():
    for mode, dim in [("pos", 2), ("pos_vel", 4), ("pos_vel_theta", 6)]:
        cfg = PTRSimConfig(state_mode=mode)
        env = PTRSimEnv(cfg)
        obs, _ = env.reset(seed=0)
        assert obs["state"].shape == (1, dim)


def test_truncation_at_max_steps():
    cfg = PTRSimConfig(init_regions=[(-1.0, -1.0, -1.0, -1.0)], goal_center=(0.99, 0.99),
                              goal_radius=0.01, max_steps=5)
    env = PTRSimEnv(cfg)
    env.reset(seed=0)
    truncated = False
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step([0.0, 0.0])
    assert truncated and not terminated
