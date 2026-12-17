import mujoco
import numpy as np

from sims.shapes import Circle, Box, regular_polygon, shape_asset_and_geom


def _load_single_body(asset_xml, geom_xml):
    xml = f'''
    <mujoco>
      <asset>{asset_xml}</asset>
      <worldbody>
        <body name="obj">
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" axis="0 1 0"/>
          <joint type="hinge" axis="0 0 1"/>
          {geom_xml}
        </body>
      </worldbody>
    </mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def test_hexagon_mesh_is_convex_hull_of_12_verts():
    """A hexagonal prism (2 rings of 6 verts) must hull to 20 triangular
    faces (2 hexagon caps as 4-triangle fans + 6 side quads as 2 triangles
    each = 8 + 12 = 20) -- verified once interactively, pinned here so a
    future MuJoCo version change or shapes.py refactor can't silently break
    the "vertices-only -> convex hull" assumption the polygon shape relies on."""
    poly = regular_polygon(n_sides=6, radius=0.06)
    asset, geom = shape_asset_and_geom(poly, "hex", thickness=0.02, extra='density="1000"')
    m, d = _load_single_body(asset, geom)
    assert m.mesh_facenum[0] == 20
    assert m.mesh_vertnum[0] == 12
    assert m.body_mass[m.body("obj").id] > 0


def test_circle_and_box_mass_scale_with_area():
    """Same density + thickness -> mass should scale with cross-sectional
    area (a physical sanity check on the density-based auto-mass, not a
    MuJoCo-internals check)."""
    density, thickness = 1000.0, 0.02
    circle = Circle(radius=0.05)
    box = Box(half_x=0.05, half_y=0.05)  # same bounding box, ~4/pi x more area than the inscribed circle

    masses = {}
    for shape, name in [(circle, "circle"), (box, "box")]:
        asset, geom = shape_asset_and_geom(shape, name, thickness, extra=f'density="{density}"')
        m, d = _load_single_body(asset, geom)
        masses[name] = m.body_mass[m.body("obj").id]

    expected_ratio = box.area() / circle.area()
    actual_ratio = masses["box"] / masses["circle"]
    assert abs(actual_ratio - expected_ratio) < 1e-3, (
        f"mass ratio {actual_ratio:.4f} should match area ratio {expected_ratio:.4f}")


def test_convex_polygon_area_matches_shoelace_for_known_square():
    # A square of half-width 0.05 traced as a polygon should match Box's area exactly.
    from sims.shapes import ConvexPolygon
    sq = ConvexPolygon(((0.05, 0.05), (-0.05, 0.05), (-0.05, -0.05), (0.05, -0.05)))
    assert abs(sq.area() - 0.01) < 1e-9  # (0.1)^2 = 0.01
