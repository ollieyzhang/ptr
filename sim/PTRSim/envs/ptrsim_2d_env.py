"""PTRSim2DEnv -- a PTRSimEnv preset: a U-shape obstacle rotated 90
degrees counter-clockwise about Z, with the goal placed at the U's own
center and a directly tunable passage width, for building a
narrow-passage/insertion-style reaching curriculum.

Geometry (verified numerically before writing this module -- see the
rotation check in the conversation this was built from): u_shape()'s
default "up" opening (base at the bottom, walls left/right) becomes, after
a 90 degree CCW rotation, a "C" opening WEST: the two side walls (already
congruent -- both built from the same `wall` Box template in u_shape())
become horizontal bars at the top and bottom, spanning the FULL width; the
former base becomes a vertical closing wall on the EAST side. The result
is a uniform-height horizontal corridor (open to the west, closed to the
east) with the goal sitting inside it. The corridor height (the "passage")
is `u_width - 2*wall_thickness`; increasing `wall_thickness` (equivalently,
passing a smaller `passage_width`) narrows it.
"""
from __future__ import annotations

import math

from config.ptrsim_config import ObstacleSpec, PTRSimConfig
from envs.ptrsim_env import PTRSimEnv
from sims.shapes import Box, rotate_obstacles, u_shape


class PTRSim2DEnv(PTRSimEnv):
    def __init__(self, *, passage_width: float = 0.3, u_width: float = 0.9, corridor_length: float = 0.9,
                center: tuple[float, float] | None = None, edge_margin: float = 0.05,
                robot_shape: Box | None = None, render_mode: str | None = None, **config_overrides):
        """
        Args:
            passage_width: the corridor gap the robot must fit through, in
                meters. Must be < u_width (else wall_thickness would be
                <=0). Shrink this to build progressively harder variants.
            u_width: the U's overall footprint span (same meaning as
                u_shape()'s `width`/`height`, which are equal here).
            corridor_length: how far the corridor extends from its open
                (west) end to the closing wall (east) -- same meaning as
                u_shape()'s `height` pre-rotation.
            center: where to place the U's own center (= the goal center,
                since the goal sits there) in world coordinates. Defaults
                to None, which auto-places it so the closing wall (east
                side, post-rotation) sits `edge_margin` in from the
                domain's right edge (x = bounds) -- NOT at the domain's own
                center, which was the bug in the first version of this
                class (goal_center defaulted to (0,0), coinciding with the
                domain center only because bounds happens to be symmetric).
            edge_margin: clearance between the closing wall's outer face
                and the domain's right edge, in meters. Only used when
                `center` is None.
            robot_shape: must be a Box (the goal radius is derived from
                "half the robot's longer side", which only makes sense for
                a Box). Defaults to Box(half_x=0.05, half_y=0.03), the same
                robot used in run_demo_showcase.py.
            **config_overrides: forwarded to PTRSimConfig (e.g.
                control_mode="admittance", init_regions=[...], bounds=...,
                etc.) -- anything not already fixed by this preset.
        """
        robot_shape = robot_shape or Box(half_x=0.05, half_y=0.03)
        if not isinstance(robot_shape, Box):
            raise ValueError(f"PTRSim2DEnv requires a Box robot_shape (goal radius is derived from "
                            f"'half the robot's longer side'), got {type(robot_shape).__name__}")
        if not (0 < passage_width < u_width):
            raise ValueError(f"passage_width ({passage_width}) must be in (0, u_width={u_width})")

        wall_thickness = (u_width - passage_width) / 2
        self.passage_width = passage_width
        self.wall_thickness = wall_thickness

        if center is None:
            # The closing wall's outer-face distance from the U's own
            # center is governed by corridor_length/2, NOT u_width/2 --
            # verified by hand-deriving the rotated geometry: u_width sets
            # the group's north-south span (independent of wall_thickness),
            # corridor_length sets its east-west depth (also independent
            # of wall_thickness). Using u_width here was a real bug caught
            # by a regression test, not a style choice.
            bounds = config_overrides.get("bounds", PTRSimConfig.bounds)
            center = (bounds - corridor_length / 2 - edge_margin, 0.0)
        self.center = center

        upright = u_shape(center=center, width=u_width, height=corridor_length,
                          thickness=wall_thickness, opening="up")
        rotated = rotate_obstacles(upright, angle=math.pi / 2, pivot=center)
        obstacles = [ObstacleSpec(shape, pose, name=f"u_{i}") for i, (shape, pose) in enumerate(rotated)]

        goal_radius = max(robot_shape.half_x, robot_shape.half_y)  # half of the robot's longer side

        cfg_kwargs = dict(goal_center=center, goal_radius=goal_radius, robot_shape=robot_shape,
                          obstacles=obstacles)
        cfg_kwargs.update(config_overrides)
        cfg = PTRSimConfig(**cfg_kwargs)
        super().__init__(cfg, render_mode=render_mode)
