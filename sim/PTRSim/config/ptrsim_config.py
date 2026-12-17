"""Configuration schema for the MuJoCo Reach2D-with-shapes environment.

All physical quantities are SI (meters, kilograms, seconds, Newtons) except
angles, which are radians. This is the MuJoCo-backed successor to
envs/reach2d_env.py's hand-rolled point-mass kinematics: same task
shape (circle-ish agent reaches a goal region in a bounded square, optionally
around obstacles), but the agent now has real mass, the obstacles have real
(configurable) shape, and contact is resolved by MuJoCo's constraint solver
instead of axis-separated position rejection.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sims.shapes import Box, Circle, Shape

Rect = tuple[float, float, float, float]  # (x_lo, x_hi, y_lo, y_hi), kept for reach2d_env.py compatibility


@dataclass(frozen=True)
class ObstacleSpec:
    shape: Shape
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (x, y, theta_rad)
    name: str = ""


def rect_obstacle(rect: Rect, name: str = "") -> ObstacleSpec:
    """Build a Box ObstacleSpec from an axis-aligned (xlo,xhi,ylo,yhi) rect,
    matching reach2d_env.py's Rect obstacle format exactly (same footprint,
    since MuJoCo boxes are also axis-aligned at theta=0)."""
    xlo, xhi, ylo, yhi = rect
    hx, hy = (xhi - xlo) / 2, (yhi - ylo) / 2
    cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
    return ObstacleSpec(Box(half_x=hx, half_y=hy), pose=(cx, cy, 0.0), name=name)


@dataclass
class PTRSimConfig:
    # ---- domain / task (same semantics as reach2d_env.Reach2DConfig) ----
    bounds: float = 1.0
    init_regions: list[Rect] = field(default_factory=lambda: [(-1.0, 1.0, -1.0, 1.0)])
    goal_center: tuple[float, float] = (0.8, 0.8)
    goal_radius: float = 0.15
    max_step: float = 0.05          # action delta scale, per env.step() (same unit as before)
    max_steps: int = 100             # truncation horizon, in env.step() calls
    dense: bool = False
    step_penalty: float = 0.0
    action_noise: float = 0.0

    # ---- agent + obstacle shapes (new) ----
    robot_shape: Shape = field(default_factory=lambda: Circle(radius=0.05))
    robot_density: float = 1000.0    # kg/m^3; with thickness=0.02 this gives ~0.16 kg for the default circle
    thickness: float = 0.02          # Z-extrusion depth for all planar geoms (not dynamically meaningful)
    obstacles: list[ObstacleSpec] = field(default_factory=list)
    obstacle_density: float = 2000.0  # static bodies (no joints) -- density only affects rendering/none

    # ---- compliant actuation: "impedance" or "admittance" ----
    # control_mode="impedance" (default): each env.step() action is a delta
    # on a virtual setpoint fed straight into a MuJoCo <position kp kv>
    # actuator, F = kp*(setpoint - x) - kv*xdot -- a textbook Cartesian
    # impedance law. Contact forces act directly against this spring.
    #
    # control_mode="admittance": the actuator instead uses inner_kp/inner_kv
    # (meant to be stiff -- a fast, well-tracked "hardware" position servo),
    # and a SEPARATE virtual mass-spring-damper filter
    #   M_d*x_m'' + B_d*x_m' + K_d*x_m = F_ext - F_des
    # is integrated in Python each env.step() from the SENSED contact wrench
    # F_ext (data.cfrc_ext, one control-step delayed -- causally correct: a
    # real admittance loop senses force, THEN computes, THEN commands). The
    # actuator's ctrl becomes setpoint + x_m, decoupling "how compliant it
    # feels" (M_d/B_d/K_d) from "how well the inner loop tracks" (inner_kp/kv)
    # -- the whole point of admittance over impedance on real hardware.
    control_mode: str = "impedance"    # "impedance" | "admittance"
    impedance_kp: float = 40.0         # N/m -- used when control_mode="impedance"
    impedance_kv: float = 4.0          # N*s/m
    inner_kp: float = 400.0            # N/m -- stiff inner tracker, used when control_mode="admittance"
    inner_kv: float = 40.0             # N*s/m
    admittance_mass: tuple[float, float] = (1.0, 1.0)         # M_d, kg (virtual, not the body's real mass)
    admittance_damping: tuple[float, float] = (20.0, 20.0)    # B_d, N*s/m
    admittance_stiffness: tuple[float, float] = (20.0, 20.0)  # K_d, N/m
    rotation_damping: float = 0.02    # passive joint damping on the hinge DOF (N*m*s/rad)

    # ---- hybrid motion/force control (the "full version": only meaningful
    # when control_mode="admittance") ----
    # When True, action gains 2 (or 3, with control_rotation) extra
    # components: [Fx_des_norm, Fy_des_norm] (+ [tau_des_norm]), each in
    # [-1,1], scaled by max_commanded_force/max_commanded_torque -> a
    # desired contact wrench fed into the admittance law's RHS
    # (F_ext - F_des). Free directions (no contact) are unaffected by
    # F_des/tau_des; constrained directions bias the compliance toward that
    # wrench instead of toward zero.
    action_includes_force: bool = False
    max_commanded_force: float = 20.0    # N; scales the translational force part of the action
    # Append the (one-step-delayed) sensed force to the observation -- a
    # policy trying to HIT a target force needs to see the force error.
    # (+ sensed torque too, if control_rotation is also on.)
    include_force_in_obs: bool = False

    # ---- rotational force/torque control (still 2D: exactly one rotational
    # DOF, the hinge about Z -- NOT a general 3D orientation controller) ----
    # False (default): robot_theta has NO actuator at all; rotation is
    # purely passive, driven only by contact torque + rotation_damping --
    # this is what run_verify_rotation.py relies on to isolate genuine
    # shape-dependent contact torque (a circle must show ~0 induced spin;
    # an actively-driven hinge would confound that measurement). True adds
    # a <position> actuator on the hinge, mirroring the translational
    # impedance/admittance machinery: a reference angle (driven by the
    # action's rotational motion component) under impedance OR admittance
    # control, with an optional desired-TORQUE channel when
    # action_includes_force is also True. Expands the action by 1
    # (motion: dtheta) + 1 more (force: tau_des_norm, if action_includes_force).
    control_rotation: bool = False
    max_step_rot: float = 0.05           # rad, per env.step() -- rotational analogue of max_step
    impedance_kp_rot: float = 0.05        # N*m/rad -- used when control_mode="impedance"
    impedance_kv_rot: float = 0.005       # N*m*s/rad
    inner_kp_rot: float = 0.5             # N*m/rad -- stiff inner tracker, used when control_mode="admittance"
    inner_kv_rot: float = 0.05
    # NOTE on scale: these are virtual/software parameters with no tie to
    # the body's real (tiny) rotational inertia, but they DO need to be
    # picked relative to the actual torque magnitudes the contact solver
    # produces (~0.1-2 N*m here) and the control-step rate (dt_ctrl =
    # substeps*timestep = 0.05s), not by naively scaling down the
    # translational constants by the mass/inertia ratio -- that was tried
    # first (J_d=1e-4, K_d_rot=4e-4) and diverged: torque/K_d_rot gave
    # theta_m in the HUNDREDS of radians (verified: the box spun through
    # -30 rad and kept going). Fixed by sizing K_d_rot to the actual torque
    # scale (theta_m ~ O(1 rad) for torque ~ O(1 N*m)) and J_d to keep
    # the resulting natural frequency sqrt(K_d_rot/J_d) slow relative to
    # the 20 Hz control rate.
    admittance_inertia_rot: float = 0.1    # J_d, kg*m^2 (virtual)
    admittance_damping_rot: float = 1.0    # B_d_rot, N*m*s/rad (~critically damped with the values below)
    admittance_stiffness_rot: float = 2.0  # K_d_rot, N*m/rad
    max_commanded_torque: float = 2.0     # N*m; scales the torque part of the action

    # ---- contact compliance ----
    # solref = (timeconst, dampratio): timeconst ~ how fast contact
    # penetration is corrected (seconds); dampratio=1 is critically damped.
    # solimp = (dmin, dmax, width): impedance saturation range. See
    # MuJoCo docs "Solver parameters" -- these are the two knobs that trade
    # off contact stiffness against integrator stability at a given timestep.
    contact_solref: tuple[float, float] = (0.01, 1.0)
    contact_solimp: tuple[float, float, float] = (0.6, 0.95, 0.001)
    contact_friction: tuple[float, float, float] = (0.5, 0.005, 0.0001)  # (sliding, torsional, rolling)

    # ---- simulation ----
    timestep: float = 0.002          # MuJoCo physics dt (seconds)
    substeps: int = 25               # mj_step calls per env.step() (decouples control rate from physics dt)
    integrator: str = "implicitfast"  # more stable than Euler for damped/stiff contact at this timestep

    # ---- observation ----
    # "pos": [x,y] only -- drop-in compatible with the original point-mass
    #   env's state_dim=2, but NOT Markovian for a real 2nd-order dynamical
    #   system (velocity is hidden state the policy can't observe directly).
    # "pos_vel": [x,y,vx,vy] -- the physically correct Markovian state for
    #   translation-only dynamics (default; costs 2 extra input dims to the
    #   policy network).
    # "pos_vel_theta": [x,y,vx,vy,theta,omega] -- add for asymmetric robot
    #   shapes where orientation is dynamically relevant (rotation from
    #   contact torque actually changes future behavior).
    state_mode: str = "pos_vel"

    @property
    def state_dim(self) -> int:
        return {"pos": 2, "pos_vel": 4, "pos_vel_theta": 6}[self.state_mode]
