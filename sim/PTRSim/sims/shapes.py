"""Planar shape descriptors and their MJCF representations.

Every shape lives in a body-local XY plane and is extruded by a fixed
``thickness`` in Z purely so MuJoCo (an inherently 3D engine) has a solid to
collide -- the extrusion is never dynamically meaningful in this env (the
planar body has no Z-slide joint, so it can't move out of plane; see
``scene.py``).

Convexity note: ``ConvexPolygon`` is authored as a MuJoCo ``<mesh>`` built
from vertices ONLY (no faces) -- MuJoCo then computes the convex hull of
those vertices as the collision/rendering geometry (verified empirically:
a hexagon ring of 12 vertices, top+bottom, produces the expected 20-face
prism -- see reach2d_mujoco_sim/tests/test_shapes.py). This means a
concave polygon passed here will silently become its convex hull. That's a
deliberate scope limit, not a bug: if you need a genuinely concave obstacle
(a pocket, a U-shape), compose it from multiple convex primitives instead
(see ``u_shape`` in this module), the same way the original reach2d_env.py
built its U-shape from three rectangles.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Circle:
    radius: float

    def area(self) -> float:
        return math.pi * self.radius**2

    def bounding_radius(self) -> float:
        return self.radius

    def mjcf_asset(self, name: str) -> str:
        return ""  # primitive geom, no mesh asset needed

    def mjcf_geom(self, name: str, thickness: float, extra: str = "") -> str:
        return (f'<geom name="{name}" type="cylinder" '
               f'size="{self.radius:.6f} {thickness / 2:.6f}" {extra}/>')


@dataclass(frozen=True)
class Box:
    half_x: float
    half_y: float

    def area(self) -> float:
        return 4.0 * self.half_x * self.half_y

    def bounding_radius(self) -> float:
        return math.hypot(self.half_x, self.half_y)

    def mjcf_asset(self, name: str) -> str:
        return ""

    def mjcf_geom(self, name: str, thickness: float, extra: str = "") -> str:
        return (f'<geom name="{name}" type="box" '
               f'size="{self.half_x:.6f} {self.half_y:.6f} {thickness / 2:.6f}" {extra}/>')


@dataclass(frozen=True)
class ConvexPolygon:
    """A convex polygon given as CCW or CW 2D vertices (either winding is
    fine -- MuJoCo re-derives the hull). Concave input silently becomes its
    convex hull; see module docstring."""
    vertices: tuple[tuple[float, float], ...]

    def area(self) -> float:
        # Shoelace formula.
        v = self.vertices
        n = len(v)
        s = sum(v[i][0] * v[(i + 1) % n][1] - v[(i + 1) % n][0] * v[i][1] for i in range(n))
        return abs(s) / 2.0

    def bounding_radius(self) -> float:
        return max(math.hypot(x, y) for x, y in self.vertices)

    def mjcf_asset(self, name: str) -> str:
        half_t = 0.01  # placeholder; real thickness supplied by mjcf_geom is baked into verts below
        return ""  # overridden by mjcf_geom, which needs `thickness` to build the mesh verts

    def mjcf_geom(self, name: str, thickness: float, extra: str = "") -> str:
        raise NotImplementedError("ConvexPolygon needs asset+geom together; use mjcf_asset_and_geom.")

    def mjcf_asset_and_geom(self, name: str, thickness: float, extra: str = "") -> tuple[str, str]:
        t = thickness / 2
        pts = []
        for (x, y) in self.vertices:
            pts.append((x, y, -t))
        for (x, y) in self.vertices:
            pts.append((x, y, t))
        vstr = " ".join(f"{c:.6f}" for p in pts for c in p)
        mesh_name = f"{name}_mesh"
        asset = f'<mesh name="{mesh_name}" vertex="{vstr}"/>'
        geom = f'<geom name="{name}" type="mesh" mesh="{mesh_name}" {extra}/>'
        return asset, geom


def regular_polygon(n_sides: int, radius: float) -> ConvexPolygon:
    """A regular n-gon of circumradius ``radius``, vertex 0 on +X."""
    verts = tuple((radius * math.cos(2 * math.pi * i / n_sides),
                  radius * math.sin(2 * math.pi * i / n_sides)) for i in range(n_sides))
    return ConvexPolygon(verts)


Shape = Circle | Box | ConvexPolygon


def shape_asset_and_geom(shape: Shape, name: str, thickness: float, extra: str = "") -> tuple[str, str]:
    """Uniform entry point regardless of shape type (primitives have no asset)."""
    if isinstance(shape, ConvexPolygon):
        return shape.mjcf_asset_and_geom(name, thickness, extra)
    return "", shape.mjcf_geom(name, thickness, extra)


def rotate_obstacles(obstacles: list[tuple["Shape", tuple[float, float, float]]], angle: float,
                     pivot: tuple[float, float] = (0.0, 0.0)) -> list[tuple["Shape", tuple[float, float, float]]]:
    """Rigidly rotate a list of (shape, pose=(x,y,theta)) pairs -- e.g. the
    output of u_shape() -- by ``angle`` radians (CCW positive, standard
    math convention) about ``pivot``. Shapes are unchanged; only position
    and orientation move. Useful for reusing a canonical obstacle-group
    layout (like u_shape's "up" opening) at an arbitrary orientation
    instead of hand-deriving a new layout per rotation."""
    cx, cy = pivot
    c, s = math.cos(angle), math.sin(angle)
    rotated = []
    for shape, (x, y, theta) in obstacles:
        dx, dy = x - cx, y - cy
        rx, ry = c * dx - s * dy, s * dx + c * dy
        rotated.append((shape, (cx + rx, cy + ry, theta + angle)))
    return rotated


def u_shape(center: tuple[float, float] = (0.0, 0.0), width: float = 0.9, height: float = 0.9,
           thickness: float = 0.18, opening: str = "up") -> list[tuple[Box, tuple[float, float, float]]]:
    """Three Box obstacles forming a U (opening toward ``opening``), as
    (shape, pose=(x, y, theta)) pairs -- the multi-primitive equivalent of
    reach2d_env.py's ``u_shape()``, ported to give the same concave pocket
    a single convex mesh can't represent honestly."""
    cx, cy = center
    w, h, t = width / 2, height / 2, thickness
    base = Box(half_x=w, half_y=t / 2)
    wall = Box(half_x=t / 2, half_y=h / 2)
    layouts = {
        "up": [(base, (cx, cy - h + t / 2, 0.0)),
              (wall, (cx - w + t / 2, cy, 0.0)),
              (wall, (cx + w - t / 2, cy, 0.0))],
        "down": [(base, (cx, cy + h - t / 2, 0.0)),
                (wall, (cx - w + t / 2, cy, 0.0)),
                (wall, (cx + w - t / 2, cy, 0.0))],
    }
    return layouts.get(opening, layouts["up"])
