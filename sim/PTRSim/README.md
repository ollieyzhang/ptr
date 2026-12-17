# PTRSim — shapes, obstacles, and compliant contact

A MuJoCo-backed successor to `envs/reach2d_env.py`'s hand-rolled
point-mass kinematics, organized to mirror `src/ptr`'s own layout (`envs/`,
`config/`, `training/`, `rewards/`, `tests/` — see "Layout" below) since this
is meant to grow into the simulation counterpart of `src/ptr`: comparing
online RL, offline RL, SERL, and imitation learning on the same tasks before
they run on the real robot. Same base task shape as the original env (an
agent reaches a goal circle in a bounded 2D square, optionally around
obstacles), but now:

- the agent and obstacles have **real, configurable shape** (circle, box, or
  any convex polygon), not just a point/axis-aligned rectangles;
- the agent has **real mass and moves under an impedance-controlled
  actuator**, not direct position teleportation;
- **contact is resolved by MuJoCo's constraint solver** (a genuinely
  compliant spring-damper contact model), not axis-separated position
  rejection.

**This is currently a comparative physics/geometry testbed, not yet wired
into an RL training loop.** See "What this does NOT do yet" below.

## Layout

```
PTRSim/
├── sims/       physics building blocks: shapes.py, scene.py (MJCF assembly)
├── envs/       gym.Env classes: ptrsim_env.py (PTRSimEnv, the base),
│               ptrsim_2d_env.py (PTRSim2DEnv, the narrow-passage task)
├── config/     ptrsim_config.py (PTRSimConfig, ObstacleSpec, rect_obstacle)
├── training/   (empty for now -- future train_online_rl.py / train_offline_rl.py /
│               train_serl.py / train_il.py, one per pipeline being compared)
├── rewards/    (empty for now -- future per-task reward modules, e.g. peg insertion)
├── tests/      pytest suite (28 tests)
├── runs/       run_verify_*.py, run_demo_showcase.py, run_viewer.py
└── plots/      output of the run_verify_*.py / run_demo_showcase.py scripts
```

## Installation

```bash
cd ptr/sim/PTRSim
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python mujoco numpy gymnasium matplotlib pytest scipy glfw
```

Self-contained inside `PTRSim/` — does not touch `ptr`'s own `.venv` or
`pyproject.toml`, same pattern as `sim/MagneticGripper/`.

## Quick start

```bash
.venv/bin/python -m pytest                              # 28 tests, ~0.15s
.venv/bin/python runs/run_verify_impedance.py            # step-response sanity check
.venv/bin/python runs/run_verify_contact.py              # compliant-contact sanity check
.venv/bin/python runs/run_verify_rotation.py             # shape-dependent contact torque (passive)
.venv/bin/python runs/run_verify_admittance.py           # admittance vs impedance, same wall scenario
.venv/bin/python runs/run_verify_hybrid_force.py         # commanding a desired contact force (hybrid motion/force)
.venv/bin/python runs/run_verify_rotation_control.py     # rotational impedance/admittance/hybrid torque control
.venv/bin/python runs/run_verify_ptr_sim_2d.py           # PTRSim2DEnv: rotated U, narrow-passage reachability
.venv/bin/python runs/run_demo_showcase.py               # grid-of-starts rollout around a U-pocket + hexagon pillar
.venv/bin/python runs/run_viewer.py --scenario showcase --loop   # interactive MuJoCo viewer (needs a display)
```

Each `run_verify_*.py` prints the actual numbers behind its claim (settling
time, penetration depth, contact force, induced angular velocity) and saves
a plot to `plots/`. All scripts in `runs/` add their parent directory to
`sys.path` so `from config.ptrsim_config import ...`-style imports resolve
regardless of being one level deeper than the package dirs they import from.

## Design decisions and why

**Planar constraint is exact, not approximate.** The robot body has exactly
two slide joints (X, Y) and one hinge joint (Z rotation) — no Z-slide, no
X/Y-hinge. It has literally zero DOF out of the Z=0 plane, so this is a true
2D simulation running inside a 3D engine, not a 3D sim clamped to look 2D.
Gravity is zero throughout (irrelevant given the constraint, but set
explicitly for clarity). See `sims/scene.py`.

**Action = delta on a virtual setpoint, fed through an impedance actuator.**
Each `env.step(action)` accumulates `action * max_step` onto a persistent
2D setpoint (clipped to the domain bounds), exactly like the original env's
delta semantics. That setpoint drives a MuJoCo `<position kp kv>` actuator
per translational axis, i.e. `F = kp*(setpoint - x) - kv*xdot` — a textbook
Cartesian impedance law. Under contact, actual position can lag or deviate
from the setpoint; that deviation **is** the compliance, not an artifact.
`impedance_kp`/`impedance_kv` in `PTRSimConfig` are the tunable
stiffness/damping gains. Verified: `run_verify_impedance.py` shows a clean,
lightly-underdamped step response (settles to <1% error in 4 env-steps /
200ms, <2% overshoot, kp=40 kv=4).

**Contact compliance comes from MuJoCo's `solref`/`solimp`, not a hand-rolled
spring.** `run_verify_contact.py` drives the setpoint 5x past a wall's far
face and confirms: no tunneling, bounded penetration (max 0.0023m, ~4.6% of
the robot's 0.05m radius), no solver divergence, and — the strongest
consistency check — the steady-state contact normal force (31.98N) matches
`kp * (setpoint - x)` (31.98N) to within 2%. The actuator's virtual spring
and the contact solver's reaction force are correctly coupled; this isn't
two independent approximations that happen to look OK.

**Shapes: primitives for circle/box, convex-hull mesh for anything else.**
`sims/shapes.py`'s `ConvexPolygon` is authored as a MuJoCo
`<mesh>` given ONLY vertices (two rings at ±thickness/2) — MuJoCo computes
the convex hull automatically (verified: a 12-vertex hexagon prism hulls to
exactly 20 faces, `test_shapes.py::test_hexagon_mesh_is_convex_hull_of_12_verts`).
**A concave polygon passed here silently becomes its convex hull.** For a
genuinely concave obstacle (a pocket, a U-shape), compose it from multiple
convex primitives instead — `shapes.u_shape()` does exactly this (3 Box
obstacles), the same decomposition trick the original `reach2d_env.py` used.
This is a deliberate scope limit (see the simulation-engineer pipeline's
"don't feed a concave mesh to a convex-hull pipeline" principle), not an
oversight.

**Rotation is real and shape-dependent — verified against a negative
control.** `run_verify_rotation.py` drives a robot straight at an
off-center pillar with friction OFF, isolating pure geometric effects: a
circle shows ~0 induced spin (0.0001 rad/s — a frictionless contact normal
always passes through a circle's own center, zero moment arm, by
definition), a box shows real spin (5.77 rad/s, 65,000x larger) from the
same off-center contact on its flat face. **With friction on, even a circle
spins** (tangential friction acts at the surface, offset from center by the
radius — this is real physics, e.g. a ball rubbing a wall, not a bug). The
original point-mass env structurally could not produce either behavior; it
had no rotational DOF at all.

**Markov state changed from `[x,y]` to `[x,y,vx,vy]` by default.** The
original env was pure kinematic teleportation — position alone was a valid
Markov state. This env has real 2nd-order dynamics (mass + forces), so
position alone is **not** Markovian; velocity is now part of the state.
`PTRSimConfig.state_mode` defaults to `"pos_vel"` (4D). `"pos"` (2D)
is kept for drop-in compatibility with code that assumes state_dim=2, but
is knowingly non-Markovian if you pick it. `"pos_vel_theta"` (6D) adds
orientation + angular velocity, relevant once the robot shape is asymmetric
enough that orientation affects future contact behavior. (The existing
`train_reach2d.py` SAC agent's network infers its input width from
`observation_space.sample()` automatically — no code change needed there to
consume any of the three modes.)

## Impedance vs. admittance, and hybrid motion/force control

`PTRSimConfig.control_mode` selects between two compliant-actuation
schemes, both driven by the same 2D motion-delta action:

**`"impedance"` (default, unchanged from the original build)**: the
`<position kp kv>` actuator IS the compliance -- `F = kp*(setpoint - x) -
kv*xdot`. Motion error in, force out.

**`"admittance"`**: the actuator (`inner_kp`/`inner_kv`, meant to be stiff —
a fast, well-tracked "hardware" position servo) is decoupled from the
compliance, which instead comes from a virtual mass-spring-damper filter
integrated in Python each `env.step()`:

```
M_d * x_m'' + B_d * x_m' + K_d * x_m = F_ext - F_des
ctrl = setpoint + x_m
```

`F_ext` is the sensed contact wrench (`data.cfrc_ext`, one control-step
delayed — a real sense→compute→command admittance loop; note this requires
an explicit `mujoco.mj_rnePostConstraint()` call, verified empirically:
`cfrc_ext` reads all-zero after `mj_step` alone despite an active 32N
contact). `F_des` defaults to zero (pure passive compliance, verified in
`run_verify_admittance.py`: steady-state `x_m` matches the closed-form
`F_ext / K_d` to 0.00% error).

**Hybrid motion/force control (`action_includes_force=True`)** exposes
`F_des` through the action: a 4D action `[dx, dy, Fx_des_norm, Fy_des_norm]`
(the last two scaled by `max_commanded_force`). This is where a real,
non-obvious result showed up rather than something assumed to just work:

- With `K_d > 0` (proportional-only law), commanding `F_des = -10 N` into a
  wall settles at `F_ext = -25 N` — a **persistent 15N offset**. This is
  the expected behavior of any proportional controller facing a finite-
  stiffness load (the virtual spring `K_d` and the wall's own contact
  compliance act like two springs in series; neither is "in charge," so the
  equilibrium splits the difference).
- With `K_d = 0`, the spring term vanishes and the law becomes a **pure
  integrator of the force error** (`M_d*x_m'' + B_d*x_m' = F_ext - F_des`).
  Verified: `F_ext` converges to `F_des` to within 0.0003N (`run_verify_hybrid_force.py`,
  pinned as `test_hybrid_force_control_pure_integrator_tracks_exactly`).
  **If exact force tracking is what you want, `K_d=0` (integral action) is
  the correct choice, not a tuning detail** — this is the standard reason
  real force controllers include an integrator, not a simulation quirk.

`include_force_in_obs=True` appends the sensed force to the observation —
necessary if a policy is expected to learn to hit a target force, since it
needs to see the force error to close that loop.

## Rotational force/torque control (still 2D)

`control_rotation=True` extends everything above to the hinge DOF -- still
exactly one rotational axis (Z), not a general 3D orientation controller.
Default is `False`: the hinge has NO actuator at all (purely passive,
driven only by contact torque + `rotation_damping`) -- this is what
`run_verify_rotation.py`'s circle-vs-box negative control relies on, so it's
off by default rather than assumed safe to enable everywhere.

When on, the action gains a `dtheta` component (motion) and, if
`action_includes_force`, a `tau_des_norm` component (torque reference) --
`[dx, dy, dtheta, Fx_des, Fy_des, tau_des]` in the fullest configuration.

**A real tuning mistake, found and fixed, not assumed away**: the first
attempt scaled the rotational admittance constants down from the
translational ones by the mass/inertia ratio (`J_d=1e-4`, `K_d_rot=4e-4`).
This diverged -- traced step-by-step, `theta_m` reached **-30 rad** (the box
spun through the pillar contact and kept going) because actual contact
torques (~0.1-2 N*m) are NOT smaller just because the virtual inertia is
small; `torque/K_d_rot` blew up. Fixed by sizing `K_d_rot` to the actual
torque scale instead (`K_d_rot=2.0`, `J_d=0.1`) -- see the config module's
comment for the reasoning.

**Verification had to change approach for rotation.** The translational
wall-push test (drive straight into an infinite wall) has a genuine static
equilibrium to check `x_m == F_ext/K_d` against. The rotational analogue
(a box catching a wall's corner) does NOT: traced explicitly, torque
changes 10x within ~15 control steps -- faster than the filter's own
~1.4s natural period -- and the box eventually spins clear of the corner
entirely. Rather than assume convergence, `run_verify_rotation_control.py`
independently re-integrates the exact same discrete ODE from the recorded
torque trace and requires a **bit-exact match (0.00e+00 rad max error)**
against the env's own `theta_m` -- this verifies the integration is
implemented correctly regardless of whether the physical scenario ever
settles.

For hybrid torque tracking, the corner-catch geometry doesn't sustain
contact long enough to demonstrate convergence, so a 3-wall **corridor**
(width barely exceeding the robot's own extent) jams the box into a
genuine sustained equilibrium instead (verified: theta oscillates within
+/-0.004 rad and self-corrects, contact sustained 60+ steps). There,
`K_d_rot=0` (integrator) reaches `torque=0.00529 N*m` against
`tau_des=0.006` (offset 0.00071), vs. `K_d_rot=2.0` (proportional)
settling at `0.00122 N*m` (offset 0.00478) -- the same qualitative
integrator-beats-proportional result as translation, though noisier and
not as exactly converged (this is a messier multi-contact jammed
equilibrium, not a single clean spring-in-series) -- reported honestly in
`plots/rotational_control.png` rather than cherry-picked.

## What's verified (with real numbers, not just "looks right")

| Claim | Check | Result |
|---|---|---|
| Impedance settles, doesn't oscillate/blow up | step response | settles <1% error in 200ms, <2% overshoot |
| Contact is compliant, bounded, no tunneling | setpoint driven 5x past a wall | max penetration 0.0023m (4.6% of radius); force balance within 2% |
| Rotation is genuinely shape-dependent | frictionless circle vs box | circle ~0 rad/s, box 5.77 rad/s (65,000x) |
| Start sampling is always collision-free | 20 seeds vs a box obstacle | 0/20 failures |
| Convex-hull mesh generation is correct | 12-vert hexagon ring | exactly 20 faces (pinned as regression test) |
| Scripted demos still reach the goal | 5/5 episodes, no obstacles | all terminate via goal, not truncation |
| Admittance filter matches its own closed-form equilibrium | `x_m` vs `F_ext/K_d` | 0.00% error |
| Hybrid force control: `K_d=0` tracks `F_des` exactly, `K_d>0` doesn't | commanded -10N into a wall | K_d=0: -10.000N (exact); K_d=20: -25N (15N offset) |
| Rotational admittance ODE is integrated correctly, even mid-transient | independent replay of the same ODE from the recorded torque trace | 0.00e+00 rad max error |
| Rotational hybrid torque: integrator beats proportional (same pattern as translation, noisier) | commanded 0.006 N*m in a jammed corridor | K_d_rot=0: 0.00529 N*m; K_d_rot=2.0: 0.00122 N*m |

All of the above are pytest-enforced in `tests/` (21
tests, run in ~0.15s) plus reproducible via the `run_verify_*.py` scripts,
which print the underlying numbers and save plots to `plots/`.

## What this does NOT do yet

- **Not wired into `train_reach2d.py` / the RLPD ablation in `tmp/`.** Those
  experiments run in the main `ptr` `.venv` (jax + serl_launcher); this sim
  intentionally lives in its own isolated venv (mujoco only) per your
  request. Bridging the two is a separate decision — either add `mujoco` to
  `ptr`'s main venv (likely low-conflict-risk, mujoco has no jax
  dependency) or keep them separate and communicate over a process
  boundary. Not resolved here.
- **No interactive viewer yet** (MagneticGripper's `--viewer` /
  `mujoco.viewer.launch_passive` pattern isn't ported over). `render_mode="rgb_array"`
  + `mujoco.Renderer` gives offscreen frames only (see `run_demo_showcase.py`).
- **`u_shape()` only implements "up"/"down" openings**, not "left"/"right"
  (the original `reach2d_env.py` had all four; porting the other two is
  mechanical, just not done yet).
- **Only `rect_obstacle()` gives Rect-tuple compatibility** with the
  original env's `list[Rect]` obstacle format; there's no automatic
  converter for a full existing `Reach2DConfig.obstacles` list.
- **The sensed wrench fed to the admittance law is unfiltered.** `cfrc_ext`
  at contact onset can be a noisy, impulsive one-step reading (see the
  transient spikes in `plots/admittance_vs_impedance.png` and
  `plots/hybrid_force_control.png` before settling); a real force sensor
  would typically be low-pass filtered before the admittance law sees it.
  Not added here — worth revisiting if transient behavior (not just steady
  state) matters for a downstream task.
- **No tuning guidance for `M_d`/`B_d`/`K_d` (or their rotational
  counterparts) given a target response time** or damping ratio. The
  current defaults were picked to make the verification scenarios legible,
  not derived from a task requirement — and, for rotation, the first guess
  was wrong and had to be corrected by tracing an actual divergence (see
  "Rotational force/torque control" above).
- **Rotational hybrid torque tracking is noisier and less exact than
  translation's.** The corridor-jam scenario needed to get a sustained
  equilibrium is a messier multi-contact configuration than the
  single-wall push used for translation; `K_d_rot=0` gets close to
  `tau_des` (0.00529 vs 0.006 N*m) but not to translation's 0.0003N
  precision. Worth revisiting with a cleaner sustained-torque scenario if
  exact rotational force tracking matters downstream.
- **The demo showcase surfaced a real, uninvestigated failure mode**: with a
  box-shaped robot navigating a U-pocket + hexagon pillar via a greedy
  scripted controller, 2/33 grid starts failed — one trajectory got stuck
  between the pocket's rim and the hexagon (see `plots/showcase_rollouts.png`,
  the red trajectory). This is plausibly the same "greedy exploration hits a
  local trap" phenomenon the original env's U-shape was designed to create
  (motivating RLPD/intervention over pure imitation) — but it hasn't been
  characterized further here.
