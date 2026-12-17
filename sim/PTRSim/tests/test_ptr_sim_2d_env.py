import numpy as np
import pytest

from sims.shapes import Circle
from envs.ptrsim_2d_env import PTRSim2DEnv


def test_upper_and_lower_boxes_are_congruent():
    env = PTRSim2DEnv(passage_width=0.3)
    shapes = [(round(o.shape.half_x, 6), round(o.shape.half_y, 6)) for o in env.cfg.obstacles]
    assert shapes[1] == shapes[2], "the two side walls (post-rotation: upper/lower) must be the same shape"
    env.close()


def test_goal_radius_is_half_the_robots_longer_side():
    env = PTRSim2DEnv(passage_width=0.3)  # default robot: Box(half_x=0.05, half_y=0.03)
    assert env.cfg.goal_radius == pytest.approx(0.05)
    env.close()


def test_default_placement_is_near_right_edge_not_domain_center():
    """Regression guard for the exact bug reported: the first version
    hardcoded center=(0,0), which coincided with the domain center only
    because bounds happens to be symmetric -- not because that's where the
    U was supposed to go. Default should place the closing wall near the
    domain's right edge (x=bounds), with the goal at the U's own center,
    which must NOT be the domain's center."""
    env = PTRSim2DEnv(passage_width=0.3, u_width=0.9, corridor_length=0.9, edge_margin=0.05)
    bounds = env.cfg.bounds
    assert env.cfg.goal_center != (0.0, 0.0)
    assert env.cfg.goal_center[0] > 0, "should be shifted toward the right (+x) edge"
    closing_wall = env.cfg.obstacles[0]  # u_shape's first entry is the base -> closing wall post-rotation
    # Shape is rotated 90 degrees, so its WORLD-frame x-extent is its
    # LOCAL half_y (the rotation swaps which local axis aligns with world x).
    outer_face_x = closing_wall.pose[0] + closing_wall.shape.half_y
    assert outer_face_x == pytest.approx(bounds - 0.05, abs=1e-9)
    env.close()


def test_explicit_center_overrides_the_auto_placement():
    env = PTRSim2DEnv(passage_width=0.3, center=(-0.3, 0.2))
    assert env.cfg.goal_center == (-0.3, 0.2)
    env.close()


def test_rejects_non_box_robot_shape():
    with pytest.raises(ValueError, match="Box"):
        PTRSim2DEnv(robot_shape=Circle(radius=0.05))


def test_rejects_passage_width_outside_valid_range():
    with pytest.raises(ValueError):
        PTRSim2DEnv(passage_width=1.5, u_width=0.9)  # passage can't exceed the U's own footprint
    with pytest.raises(ValueError):
        PTRSim2DEnv(passage_width=-0.1)


def test_wide_passage_reachable_narrow_passage_blocked():
    """The actual behavioral claim, not just geometry: a passage above the
    robot's blocking dimension (0.06 m, un-rotated height) must be
    reachable; one below it must not be."""
    def try_reach(passage_width, n_steps=200, start=(-0.7, 0.0)):
        env = PTRSim2DEnv(passage_width=passage_width,
                          init_regions=[(start[0], start[0], start[1], start[1])])
        env.reset(seed=0)
        reached = False
        for _ in range(n_steps):
            pos = env._pos()
            d = np.asarray(env.cfg.goal_center, np.float32) - pos
            n = np.linalg.norm(d)
            a = d / n if n > 1e-6 else np.zeros(2, np.float32)
            _, _, terminated, truncated, _ = env.step(np.clip(a, -1, 1))
            if terminated:
                reached = True
                break
            if truncated:
                break
        env.close()
        return reached

    assert try_reach(0.3) is True
    assert try_reach(0.04) is False
