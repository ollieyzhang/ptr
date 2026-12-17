"""Assembles a complete MJCF XML string from a PTRSimConfig.

Generated (not hand-authored) on purpose: unlike a fixed-topology scene
(one gripper, one object), the number and shape of obstacles here is itself
a config variable, so the scene has to be built programmatically. See
reach2d_mujoco_sim/config.py's module docstring for the contrast with the
MagneticGripper sim's static-XML + property-override pattern.

Planar-motion convention: the robot body has exactly two slide joints (X, Y)
and one hinge joint (Z rotation) -- no Z-slide, no X/Y-hinge. This is an
EXACT planar constraint (not an approximation): the body has literally zero
degrees of freedom out of the Z=0 plane, so gravity direction is irrelevant
and is set to zero throughout. Obstacles are static (no joints) at a fixed
(x, y, theta) pose in the same plane.
"""
from __future__ import annotations

from config.ptrsim_config import PTRSimConfig
from sims.shapes import shape_asset_and_geom


def build_mjcf(cfg: PTRSimConfig) -> str:
    assets: list[str] = []
    bodies: list[str] = []

    contact_extra = (f'friction="{" ".join(f"{v:.6f}" for v in cfg.contact_friction)}" '
                     f'solref="{cfg.contact_solref[0]:.6f} {cfg.contact_solref[1]:.6f}" '
                     f'solimp="{cfg.contact_solimp[0]:.6f} {cfg.contact_solimp[1]:.6f} {cfg.contact_solimp[2]:.6f}"')

    robot_asset, robot_geom = shape_asset_and_geom(
        cfg.robot_shape, "robot_geom", cfg.thickness,
        extra=f'density="{cfg.robot_density:.6f}" rgba="0.15 0.4 0.9 1" {contact_extra}')
    if robot_asset:
        assets.append(robot_asset)

    bodies.append(f'''
    <body name="robot" pos="0 0 0">
      <joint name="robot_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="robot_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="robot_theta" type="hinge" axis="0 0 1" damping="{cfg.rotation_damping:.6f}"/>
      {robot_geom}
      <site name="robot_site" pos="0 0 0" size="0.005" rgba="1 1 0 1" group="3"/>
    </body>''')

    for i, obs in enumerate(cfg.obstacles):
        name = obs.name or f"obstacle_{i}"
        asset, geom = shape_asset_and_geom(
            obs.shape, f"{name}_geom", cfg.thickness,
            extra=f'density="{cfg.obstacle_density:.6f}" rgba="0.85 0.35 0.15 1" {contact_extra}')
        if asset:
            assets.append(asset)
        x, y, theta = obs.pose
        bodies.append(f'''
    <body name="{name}" pos="{x:.6f} {y:.6f} 0" euler="0 0 {theta:.6f}">
      {geom}
    </body>''')

    asset_block = "\n    ".join(assets)
    body_block = "\n".join(bodies)

    act_kp, act_kv = ((cfg.inner_kp, cfg.inner_kv) if cfg.control_mode == "admittance"
                     else (cfg.impedance_kp, cfg.impedance_kv))
    act_kp_rot, act_kv_rot = ((cfg.inner_kp_rot, cfg.inner_kv_rot) if cfg.control_mode == "admittance"
                             else (cfg.impedance_kp_rot, cfg.impedance_kv_rot))
    theta_actuator = (f'<position name="act_theta" joint="robot_theta" '
                      f'kp="{act_kp_rot:.6f}" kv="{act_kv_rot:.6f}"/>') if cfg.control_rotation else ""

    b = cfg.bounds
    return f'''<mujoco model="reach2d">
  <compiler angle="radian"/>
  <option timestep="{cfg.timestep:.6f}" gravity="0 0 0" integrator="{cfg.integrator}"/>
  <asset>
    {asset_block}
    <texture name="grid" type="2d" builtin="checker" rgb1="0.9 0.9 0.9" rgb2="0.7 0.7 0.7" width="256" height="256"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" reflectance="0"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="1 1 1" directional="true"/>
    <camera name="topdown" pos="0 0 {2.2 * b:.3f}" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <geom name="floor" type="plane" pos="0 0 -0.03" size="{b:.3f} {b:.3f} 0.01" material="grid_mat"
         contype="0" conaffinity="0"/>
    {body_block}
  </worldbody>
  <actuator>
    <position name="act_x" joint="robot_x" kp="{act_kp:.6f}" kv="{act_kv:.6f}"/>
    <position name="act_y" joint="robot_y" kp="{act_kp:.6f}" kv="{act_kv:.6f}"/>
    {theta_actuator}
  </actuator>
</mujoco>
'''
