# Knowns and Unknowns about `mmt_zebase`

> Notes compiled by reading the `mmt_zebase` repo as a senior robotics engineer.
> Goal: understand how TRI designs and maintains a full-stack mobile-manipulator
> codebase, so the same patterns can be reused for a from-scratch robot project.
> Organized along the robot-development stack: **Hardware** then **Software**.
> File/class references are relative to the repo root (external deps noted as `@mmt_*`).

---

## 0. What `mmt_zebase` actually is

`mmt_zebase` is **not** just a low-level device driver — it is the *entire on-robot
software stack* for a **family** of mobile manipulators that share a common chassis
(zeroErr steering actuators + Elmo drive actuators, hence "z-e-base"). One repo builds
many robot "species": e.g. `tzt*` (TRI chassis, CubeMars-driven custom 3-DOF arms,
zeroErr lift, pan-tilt head) and `zzk`/`tzk*` (zeroErr chassis, dual 7-DOF Kinova Gen3
arms + Robotiq grippers). See [README.md](../../mmt_zebase/README.md).

`mmt_zebase` is the robot-specific *integration layer*; the reusable framework and
algorithms live in sibling Bazel modules (`@mmt_system`, `@mmt_robot`, `@mmt_behavior`,
`@mmt_nav`, `@mmt_cv`, `@mmt_mapper`, `@mmt_hardware_*`).

---

# PART A — HARDWARE

## A.1 Mobile base
* **Drive/steer:** 4 zeroErr steering actuators + 4 Elmo (or ODrive "Botwheel") drive
  wheels — an independently-steered wheeled base. Node IDs are commissioned per
  `hardware/README.md` on a dedicated `chassis_can` bus.
* Localization for the base is **vision-based against a pre-built map** (see B.2), with
  wheel **odometry** only for short-range local-frame tracking (drift limits the local
  planner to ~2 m per plan).

## A.2 Arms, lifter, head, end-effectors
* **Lifter:** a zeroErr-based linear lift (vertical prismatic axis), on `lift_head_can`.
* **Arms:** either custom TRI 3-DOF arms (CubeMars actuators, `tzt*`) or **dual 7-DOF
  Kinova Gen3** (`zzk`/`tzk*`) on `left_arm_can` / `right_arm_can`.
* **Head:** zeroErr pan-tilt (carries the head stereo pair).
* **End-effectors:** Robotiq grippers (Kinova variants) and/or a **suction tool**
  (pump + valve bank driven via ODrive/GPIO, `mmt/zebase/modules/suction_tool`).

## A.3 Sensors
* **Cameras (primary sensing):** Basler GigE industrial cameras, PTP-time-synced and
  hardware-triggered — a head stereo pair plus per-arm cameras. **No LiDAR.**
* **Force/torque:** wrist F/T sensors feed the compliant/guarded control (see B.5) and
  grasp detection. **Two sensors, split by robot species:**
  - **Kinova robots (`zzk`/`tzk*`): Sunrise Instruments (SRI)** F/T sensor, wired through
    the **Kinova Gen3 arm's expansion board** (serial over Ethernet-TCP in all shipping
    configs — `force_torque_interface: "kEthernetTcp"`, `ft_sensor_ip_address`
    `10.20.0.50` left / `10.20.0.51` right; UART also supported). Driver: `SerialSunriseFt`
    in `@mmt_hardware_kinova` (`mmt/hardware/sunrise_ft_sensor/sunrise_ft.{h,cc}`).
  - **Custom-arm robots (`tzt*`/`tzts*`): ATI Net F/T** (ATI Net Box / NETCANOEM) on a
    **CAN** bus (`ati_buses`, 2 per robot — one per arm). Driver: `AtiNetCan` /
    `AtiNetCanBus` in `@mmt_hardware_can` (`mmt/hardware/ati_net_can/`).
  - Both are selected/configured in `mmt/zebase/config/<species>/**/joints_control_bus.json`
    and normalized to a common `wrench` consumed by the control law (see
    [compliance deep dive](mmt_zebase_compliance_control.md) §2.1).
* **Proprioception:** joint encoders on every actuator.
* **Other:** tilt/IMU inclinometer (base attitude), power/battery telemetry, Wiferion
  wireless-charging status.

## A.4 Communication layer (robot ↔ hardware)
* **CAN/CANopen (DSP402)** is the actuator backbone, split by function into
  `chassis_can`, `lift_head_can`, `left/right_arm_can`. zeroErr steering/lift/head and Elmo
  drive speak CAN; Kinova arms use their **proprietary** protocol; Robotiq grippers use
  **serial/Modbus**; cameras use **GigE (PoE)**; tools use **USB relay / serial (FTDI)**.
  F/T sensors differ by species (see A.3): **ATI over CAN** on `tzt*`, **Sunrise over the
  Kinova expansion board (Ethernet/UART)** on `zzk`/`tzk*`.
* Per-actuator commissioning/calibration tooling lives in
  [hardware/elmo_tools/](../../mmt_zebase/hardware/elmo_tools/) and
  [hardware/zeroerr_tools/](../../mmt_zebase/hardware/zeroerr_tools/) (set gains, node IDs,
  steer offsets, firmware versions). Driver bus abstraction is `JointsControlBus`
  (`mmt/zebase/parameters/joints_control_bus.h`).
* **Kinematics source of truth = Onshape CAD**, exported/cached and **validated at build
  time** by a custom Bazel rule (`bazel/mmt_zebase_robot_description.bzl`).

---

# PART B — SOFTWARE

## B.0 Software architecture & framework (the backbone worth copying)
* **Module pattern:** every runtime component inherits `system::Module` (from
  `@mmt_system`), is wrapped by a `*_process.cc` into a `system::Process`, reads its JSON
  config, and runs an event loop. Modules `RegisterSubscriber(channel, handler)` /
  `RegisterPublisher(channel)` and never reference each other directly — full decoupling
  through channels. ~41 modules in `mmt/zebase/modules/`.
* **IPC = custom typed pub/sub over shared-memory ring buffers**, *not* ROS/DDS. Channels
  are declared once in [channels/channels.h](../../mmt_zebase/mmt/zebase/channels/channels.h)
  as `system::Channel<MsgType>{ .name=..., .num_buffers=N }`; buffer counts sized by
  rate×history (e.g. 200 Hz joint status → thousands of buffers). Compile-time type-safe.
* **Messages:** C++ structs built with `MMT_SERIALIZABLE_MEMBER(...)` + `since_version`
  tags (forward/backward compatible); ~391 headers in `mmt/zebase/messages/`. Same structs
  serialize to JSON (low-bandwidth) or msgpack (binary).
* **Robot API = the only external interface:** REST (async commands) + WebSockets
  (streaming); JSON for small data, msgpack for binary, files for meshes/tars. URL-routed
  typed handlers (`/api/v1/common/commands/move_to_posture`) translate into internal IPC
  commands. See [docs/robot_api.md](../../mmt_zebase/docs/robot_api.md),
  `mmt/zebase/api_types/`, `mmt/zebase/robot_api/`, example clients in
  `mmt/zebase/clients/` (`zzk_api_client.py`).
* **Build/config/CI:** Bazel (`mmt_launch()` per species); **schema vs. values split** —
  `parameters/` = compiled C++ struct schemas, `config/` = layered JSON values
  (instance → robot → common → CAD) with an un-versioned `~/<robot>_local_parameters`
  field override; **loopback / log-replay / Isaac-Sim** are first-class run modes; Jenkins
  builds+tests with CUDA; `git-lfs` for models/roadmaps/meshes; `CODEOWNERS` gates review;
  `mmt_deploy` + `deploy user@robot.local` pushes to robots.

## B.1 Perception
Vision-only, GPU/TensorRT-heavy, chained through channels:
* **Capture → depth:** `basler` (GigE driver, hardware-triggered) → `stereo_rectifier`
  (GPU debayer + rectify) → `stereo` (**learned stereo depth**, TensorRT) →
  `StereoDepthImage`.
* **Detection (all learned, TensorRT):** `objects_detector` (+ region/instance tracking),
  `items_detector` (detect→segment→recognize), `label_detector` (barcode/Kanban OCR),
  `metal_parts_segmenter`. `pose_estimation` does ICP-like exhaustive point-cloud
  alignment for grasp poses. `robot_mask` removes the robot's own body from camera views.

## B.2 Representation (the world model)
* **Obstacles:** `voxel_mapper` fuses depth into a time-expiring **3D occupancy voxel
  map** consumed by every planner and collision checker.
* **Traversability:** an **elevation map** (grid of x, y, height, stddev) used by base
  navigation.
* **Global map:** a pre-built **geometric + semantic map** — PLY scene mesh + optimized
  **pose graph** (built offline in `mmt/zebase/mapping/` via visual odometry + loop
  closure, MAST3R features) used for localization.
* **Semantic databases:** `locations_map` / `items_locations_map` (kanban/flowrack slots,
  chargers, item→pose), `item_database`, and `postures` (named joint configurations).
* **Robot model:** kinematic/collision `RobotDescription` derived from Onshape (see A.4).

## B.3 Task planning
* `modules/task` is a **task state machine** with a factory of task types
  (`BxtrTask`, `GttrTask`, `LppTask`, `LearnedSimCubeTask`, …). It sequences navigation +
  manipulation + perception, and is the layer the Robot API talks to (never low-level
  control directly).
* **Learned control path:** `modules/learned_actions` runs TorchScript visuomotor
  policies; a full **data-collection → VLA_Foundry training → sim-eval** loop exists in
  Isaac Sim (`docs/simulation.md`; `rippers/` produce training NPZs from logs).

## B.4 Motion planning (three distinct layers)
* **Global base navigation** — `modules/global_navigation` sequences multi-waypoint goals
  via `RoutePlanner`/`NavigationPlanner` (graph search over the elevation map), emitting
  `NavigationCommand(kFollowPath)`. Algorithm lives in `@mmt_nav`.
* **Local base planner** — `modules/drive_planner` (`DrivePlanner`) plans short
  collision-free 2D paths against the voxel map using coarse-to-fine grid search +
  direct-route shortcuts + goal-biased sampling, **GPU collision-checked**;
  `modules/navigation` follows via a carrot-chasing `PathFollower`.
* **Arm / whole-body planning** — `modules/motion_planner`: **RRT-Connect**
  (`JointRrtModule` → `libraries/motion_planning/joint_rrt_planner.*`, bidirectional
  trees, greedy+optimal smoothing) and **PRM / dual-arm PRM**, collision-checked against
  voxel map + robot geometry, with IK solved at varying lift heights for Cartesian goals.

## B.5 Control (execution layer)
Two altitudes: a **behavior/servo layer** (`behavior_control`, real-time IK + trajectory
generation, `@mmt_robot`/`@mmt_behavior`) and a **hardware layer** (`joints_control`:
interpolates and drives CANopen at high rate, reads F/T + GPIO). The command semantics
live in `@mmt_behavior` `behavior/api_types/behavior_control.h` — a per-part `Action`
composes any of these **controller types** (see §B.6 for details):

* **Joint-space trajectory control** (default, `Command::Type::kWaypoints`) — timed
  position/velocity/acceleration joint waypoints; stiff position servo on CANopen.
* **Cartesian pose control** (`CartesianController`) — task-space point-to-point pose via
  IK, with translation/rotation velocity limits.
* **Cartesian velocity control** (`VelocityController`) — commanded tip twist with accel
  limits and timeout.
* **Hybrid Cartesian / compliant control** (`HybridCartesianController`) — the compliant
  controller (see §B.6).
* **Whole-body control** (`WholeBodyController`) — coordinate arm(s) + lift + base as one
  chain (via QP whole-body velocity IK).
* **Tare** (`TareController`) — zero/bias the wrist F/T sensor before a compliant move.
* **Guarded moves** (`EndConditions`) — force/torque **stop** and **fault** thresholds,
  plus fault-on-collision / IK-failure / timeout; results reported in `CompletionChecklist`.

IK solvers are **custom** (`@mmt_robot`): iterative numeric, QP whole-body velocity,
analytic planar/single-joint, pan-tilt-camera — **no KDL/TRAC-IK/MoveIt**. Kinematics are
custom too (no Ceres/OMPL in the control path).

## B.6 The compliant controller in detail (`HybridCartesianController`)
This is the key "compliant" controller and it is **admittance-type hybrid position/force
control**, not torque-level impedance (the actuators are position/velocity-controlled, so
compliance is realized in an outer loop from wrist F/T feedback):

* **Hybrid motion/force via 6×6 matrices:** `pose_gain_matrix`, `velocity_gain_matrix`,
  and `wrench_gain_matrix` (all `Matrix6`) blend position, velocity, and force behaviour
  **per Cartesian axis** — e.g. stiff/position-controlled in some axes, force-controlled
  in others. This is classic hybrid position/force control expressed as selection+gain
  matrices.
* **Admittance = compliance:** compliance is enabled precisely when `wrench_gain_matrix`
  is non-zero (the code derives `enable_compliance` from it and reads `wrench_target`
  force/torque). The gain maps measured wrench error → commanded Cartesian motion — an
  **admittance law**. `offset_initial_wrench` tares the sensor at start.
* **Stability aids:** `PassivityController`s (energy-based, bounded by `E_max` Joules /
  `gamma_max` Watts) keep compliant contact passive/stable; `NotchFilter`s (fixed or
  **adaptive**) suppress oscillation during contact.
* **Safety envelopes:** `pose_deviation_limit_*` and `yield_limit_*` cap how far the tip
  may deviate/yield, with `*_deceleration_to_deviation_limit` braking.
* **Bimanual coordination:** `Mode {kDefault, kDualLeader, kDualFollower}` plus
  `*_shared_target` matrices support dual-arm leader/follower compliant control.
* **Timed Cartesian paths:** `frame_T_tcp_timed_waypoints` + `kPiecewiseLinear` strategy
  for time-parameterized Cartesian motion.

*(Deprecated/legacy controllers still present: `DitherController` — superimposed dither
for seating parts; `FollowerController` — old leader-follower coupling.)*

---

# PART C — Remaining unknowns / worth a deeper pass

**Hardware side**
* **Safety chain:** e-stop, watchdogs, and fault escalation are only hinted at
  (`RobotApiFaultsList`, tilt/power monitors, guarded-move `EndConditions`) — no single
  place documents the safety architecture.
* **Base low-level control:** exact steering+drive coordination (Ackermann/holonomic?
  wheel-slip handling) lives in `@mmt_robot`/`joints_control` internals, not this repo.

**Software side**
* **`@mmt_system` framework internals:** the shared-memory channel implementation, process
  supervisor, real-time scheduling, and sim-time vs wall-time abstraction live in the
  external repo — this is the foundational piece to replicate or replace (e.g. ROS 2/DDS).
* **Control/IK internals:** now documented in **Part F** and its two deep-dive companions
  (see below), read from the `@mmt_robot` / `@mmt_behavior` sources. The **CUDA
  collision-detection kernels** are now covered too
  ([collision-detection deep dive](mmt_zebase_collision_detection_cuda.md)).
* **Global planner algorithm:** the route/elevation-map search + cost model is in `@mmt_nav`.
* **Map lifecycle at scale:** versioning, deployment (`deploy_map.cc` uses rsync), and
  keeping maps in sync with a changing facility.
* **Robot API versioning:** `docs/robot_api.md` lists semantic-release + OpenAPI SDK
  generation as an aspiration, not yet implemented.

---

# PART D — Blueprint takeaways for a from-scratch full-stack robot

1. **Decouple everything through a typed pub/sub bus**; modules know channels, not each other.
2. **Separate schema (compiled) from values (JSON config)**, with layered per-robot
   overrides and an un-versioned local override for field tuning.
3. **One repo, many robot "species"** via a launch macro that composes processes + config.
4. **Make loopback, log-replay, and sim first-class run modes** from day one.
5. **Treat CAD (Onshape) as the source of truth** for kinematics and validate at build time.
6. **Keep one shared world model** (voxel + elevation + semantic maps) that every planner reads.
7. **Layer planning** (global route → local base planner → arm/whole-body planner).
8. **Layer control and make it composable** (joint-trajectory / Cartesian pose / velocity /
   hybrid-force-compliant / whole-body / tare / guarded moves) behind one command schema;
   realize compliance as outer-loop **admittance** if your actuators are position-controlled.
9. **Expose exactly one external API** (REST + WS, JSON + binary) routed through a task
   state machine — clients never touch low-level control.
10. **Put big binary assets in git-lfs**, gate with CODEOWNERS + CI that builds *and* tests.

---

# PART E — TODOs: adding torque/impedance control on the (Kinova) arm

**Goal.** Today the whole stack is *position-commanded* and compliance is realized as
**admittance** (wrist-F/T error → Cartesian motion, §B.6). We want to evaluate/enable
**true impedance control** on the arm — command joint **torque** at 1 kHz with
τ = Jᵀ(K·Δx + D·Δẋ) + gravity/Coriolis compensation.

## E.1 Feasibility — what's already true (verified)
* **Hardware supports it.** Kinova Gen3 actuators expose `TORQUE`/`CURRENT` control modes
  and the 1 kHz cyclic command carries `set_torque_joint()` / `set_current_motor()`, with
  per-joint torque **feedback** (`JOINT_TORQUE`).
* **Torque is already sensed** in the driver (`GetJointTorques()`), just not commanded.

## E.2 Gaps that make this non-trivial (verified — these are the real work)
1. **The driver is position-only.** `KinovaGen3Arm` sets `LOW_LEVEL_SERVOING` but only
   calls `set_position()`; there is no `SetControlMode(TORQUE)` and no `SetJointTorques()`.
2. **No dynamics model anywhere.** `@mmt_robot` has kinematics, collision, trajectory —
   but **no** dynamics module (no RNEA / mass-matrix / inverse-dynamics code), and the
   `robot_description` `Inertial` struct stores only COM pose + scalar `mass`, **no inertia
   tensor**. A model-based impedance law therefore has no data or code to build on today.
3. **The command/control layer assumes position/velocity.** `behavior_control` (IK +
   trajectory → position waypoints) and `joints_control` (interpolate → position on the
   bus) have no torque command path; the safety scaffolding (passivity limits, pose
   deviation/yield limits, guarded moves) is all defined around motion commands.
4. **Arm-specific.** Only the Kinova is a realistic candidate. The custom 3-DOF (CubeMars)
   and zeroErr/Elmo actuators are configured for position/velocity and are out of scope.

## E.3 Ordered task list
1. **Decide the strategy** (pick one before coding):
   - **(a) Rely on Kinova's onboard gravity/dynamics comp** in `TORQUE` mode and add only
     the outer impedance stiffness/damping — *fastest, least modeling*; or
   - **(b) Build a full model-based impedance controller** — requires a dynamics library
     (e.g. Pinocchio/RBDL) + full inertia tensors exported from Onshape/CAD. *More work,
     more control.* Recommend starting with (a) to de-risk.
2. **Extend the Kinova driver** — add `SetControlMode(TORQUE)` and a real-time
   `SetJointTorques()` alongside `SetJointPositions()`; keep the 1 kHz cyclic loop.
3. **Add a torque path to the bus/control layer** — a control-mode field in the joints-
   control bus config, and a torque command channel/message from `behavior_control` →
   `joints_control`.
4. **Implement the impedance law** — Cartesian K/D → joint torque via Jᵀ; add it as a new
   controller type in the behavior-control command schema (sibling to
   `HybridCartesianController`).
5. **Re-plumb safety** for torque mode — torque saturation, watchdog on the 1 kHz loop,
   and re-express deviation/yield/guarded-move limits (they currently assume motion cmds).
6. **Validate in Isaac Sim first** (`docs/simulation.md`) — the sim uses position/velocity
   actuators today, so add a torque-actuation path there before touching hardware.
7. **Bench-test on one Kinova arm** with conservative gains and gravity-comp-only baseline.

## E.4 Key documents/files to study & modify
> In-repo paths are relative to `mmt_zebase`; external deps live under
> `bazel-mmt_zebase/external/<module>+/…` (Bazel cache, read-only — changes belong in the
> upstream repo).

**Hardware / driver layer (where torque commanding is added)**
* `@mmt_hardware_kinova` → `mmt/hardware/kinova/kinova_gen3_arm.{h,cc}` — the position-only
  driver; add `SetControlMode(TORQUE)` + `SetJointTorques()`. **Primary change.**
* `@mmt_hardware_kinova` → `mmt/hardware/parameters/kinova_gen3_arm_bus.h` — arm bus params.
* Kortex SDK headers (capability reference, do not edit):
  `…/mmt_hardware_kinova+/third_party/kortex/include/messages/ActuatorConfig.pb.h`
  (control-mode enum), `…/ActuatorCyclic.pb.h` (`set_torque_joint`/`set_current_motor`),
  `…/BaseCyclic.pb.h` (cyclic command/feedback). Cross-check with Kinova's official
  low-level torque-control example/docs.

**Bus & real-time control layer**
* `mmt/zebase/parameters/joints_control_bus.h` + `config/tzk*/**/joints_control_bus.json`
  — declare per-actuator control mode (add a torque option for the Kinova part).
* `mmt/zebase/modules/joints_control/` — real-time loop; add the torque command path.
* `mmt/zebase/messages/joints.h`, `mmt/zebase/messages/behavior.h` — command messages that
  may need a torque field / new controller payload.

**Control law & command schema**
* `@mmt_behavior` → `mmt/behavior/api_types/behavior_control.h` — the controller schema
  (`Action` composes `HybridCartesianController`, `CartesianController`, …); add an
  `ImpedanceController` type here. **Primary schema change.**
* `@mmt_behavior` → `mmt/behavior/behavior_control/behavior_action_control.{h,cc}` and
  `behavior_control.{h,cc}` — where the existing admittance/IK control law is implemented;
  the impedance law plugs in here.
* `@mmt_robot` → `mmt/robot/kinematics/` (for the Jacobian Jᵀ) and
  `mmt/robot/parameters/robot_description.h` — **note the missing inertia tensor**; strategy
  (b) requires extending `Inertial` and the Onshape export (`bazel/…robot_description.bzl`).

**Dynamics (only for strategy (b) — currently absent, must be introduced)**
* No file exists yet — decide between Kinova onboard comp (a) or adding a dynamics library
  + full inertial params (b). This is the single biggest unknown; scope it explicitly.

**Safety, simulation, and reference**
* `@mmt_behavior` `behavior_control.h` `EndConditions` / `PassivityController` — reuse/adapt
  for torque-mode safety.
* `mmt/zebase/modules/simulation/` + `docs/simulation.md` — add torque actuation in sim for
  validation before hardware.

---

# PART F — Deep dive: control internals (summary + links)

The detailed implementation write-ups live in three companion documents in this folder:

* **[IK solver suite](mmt_zebase_ik_solvers.md)** — the 9-solver suite (analytic + iterative
  + QP/OSQP velocity & whole-body IK), objectives, constraints, and joint-limit/collision
  handling.
* **[Compliance / hybrid-force control law](mmt_zebase_compliance_control.md)** — the
  admittance/hybrid-force law, the wrist-F/T pipeline, passivity (TDPA energy tank), notch
  filtering, safety envelopes, and dual-arm compliance.
* **[CUDA collision-detection suite](mmt_zebase_collision_detection_cuda.md)** —
  primitive-vs-voxel distance/overlap math, the GPU kernel design (body×voxel grid, atomic
  reductions), CPU vs GPU paths, and how it feeds the QP IK and the planners.

**The one-paragraph picture.** The compliant/Cartesian controllers do **not** command
torque — they run an **outer loop** that produces a corrected Cartesian reference, turned
into joint commands by IK + a jerk-limited trajectory generator, then sent to the
position/velocity servo:

```
wrist F/T + pose/vel error
   → HybridCartesianController  (admittance + passivity + notch + safety)
   → desired Cartesian accel → integrated to velocity/pose (× cycle_time)
   → DeltaPoseTrajectoryGenerator (Ruckig, jerk-limited)      [@mmt_robot/third_party/ruckig]
   → Velocity IK  (QP / OSQP)  → joint positions/velocities/accelerations
   → joints_control → CANopen / Kinova cyclic  (position/velocity servo)
```

Two external libraries dominate — **OSQP** (ADMM QP behind velocity IK,
`@mmt_solvers//mmt/solvers/osqp`) and **Ruckig** (jerk-limited trajectories) — and there is
**no dynamics/torque term anywhere** in the chain, which is exactly why compliance is
admittance and why impedance (Part E) is net-new work. Collision avoidance enters the QP as
linear constraints whose distance + Jacobian come from the CUDA collision service.

---
*Copyright note: `mmt_zebase` is TRI-proprietary; this file is internal study notes.*
