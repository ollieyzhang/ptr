# Deep dive: `mmt_zebase` CUDA collision-detection suite

> Companion to [mmt_zebase_knowns_unkowns.md](mmt_zebase_knowns_unkowns.md). This is the
> collision service used by the QP velocity IK (as avoidance constraints) and by the
> motion planners (RRT/PRM/drive-planner feasibility). See the control internals in the
> [IK solver suite](mmt_zebase_ik_solvers.md) and the
> [compliance control law](mmt_zebase_compliance_control.md).
> Source (read-only Bazel cache):
> `bazel-mmt_zebase/external/mmt_robot+/mmt/robot/collision_detection/`.
> Line numbers are approximate; file + symbol names are stable.

---

## 1. Files & role

```
collision_detection.h / .cc         → public API, CPU path, GPU orchestration, device buffers
gpu_collision_detection.h / .cu.cc  → CUDA kernels (primitive-vs-voxel)
collision_checking_utils.h / .cc    → CPU shape-pair routines (SAT / segment distance / SDF)
gjk.h                               → header-only GJK+EPA convex solver (fallback/testing)
BUILD                               → mmt_cuda_library + mmt_library targets
```

**What it computes:**
* **Self-collision** — robot body-vs-body (from a pre-built pair list).
* **Robot-vs-environment** — robot bodies vs the **voxel map** (obstacles as spheres).
* **Distance queries** — signed distance (negative = penetrating) *and* boolean overlap.
* **Feasibility** — boolean checks along planner edges; nearest-distance + normal for QP
  avoidance constraints.

**Public API (`collision_detection.h`):**
* `CheckCollisions(...)` — CPU, optional voxel map; returns collision pairs w/ distance+normal.
* `CheckCollisionsOnGpu(...)` — GPU-accelerated, same capability.
* `CheckRoadmapForCollisionsWithBoxOnGpu(...)` — one box across **many poses** vs the voxel
  map (batched roadmap feasibility).
* `GetCollisionPairsWithinDistance(threshold, ...)` — thresholded pairs for QP constraints.

---

## 2. Geometry representation

**Robot bodies** — three convex primitives (from `KinematicModel::Body`), all posed in the
root/world frame (`root_T_center`), updated each cycle in `OnBodyPoseUpdate()`:

| Primitive | Parameters (GPU form) |
|---|---|
| **Capsule** | center `Vector3f`, z-axis unit `Vector3f`, `Vector2f{radius, length}` |
| **Box** | center `Vector3f`, rotation `Matrix3f`, `Vector3f` half-dims |
| **Cylinder** | center `Vector3f`, z-axis unit `Vector3f`, `Vector2f{radius, length}` |

**Environment** — the voxel map is modeled as a **set of spheres**: centers
`std::vector<Vector3>` + a single uniform `voxel_radius`. GPU cap **`kMaxNumGpuVoxels = 1e6`**.

**Robot padding** — a uniform `robot_padding` safety margin is baked into every primitive at
pose-update time (capsule/cylinder `radius += padding`; box each half-dim grows by padding).

---

## 3. Core distance / overlap algorithms (CPU, `collision_checking_utils`)

Dispatched by shape-pair; each returns `{bool collision, double signed_distance, witness_a,
witness_b, normal_a, normal_b}`:

| Pair | Method |
|---|---|
| Capsule–Capsule | **segment–segment** closest-point distance − radius sum |
| Capsule–Sphere | segment–point closest point − radius sum |
| Box–Box | **SAT** over 9 candidate axes (3 per box) |
| Capsule–Box | SAT (segment vs box) |
| Cylinder–{Box,Capsule,Sphere,Cylinder} | **signed-distance function** + SAT |
| Sphere–Sphere | direct distance |

Signed distance (negative = penetrating) is the key output — it lets the QP treat "minimum
distance ≥ margin" as a linear constraint, and gives planners a boolean by sign.

**GJK + EPA (`gjk.h`)** is a *complete* generic convex solver (support functions for
sphere/capsule/box/cylinder; simplex + EPA polytope expansion; returns signed distance +
witnesses + normal). It is **present but not the default self-collision path** — the
dedicated SAT/segment routines are used instead; GJK is a fallback/testing backend. It has a
bounding-sphere early-out for boolean-only queries.

---

## 4. CUDA / GPU design (`gpu_collision_detection.cu.cc`)

The GPU accelerates the **expensive part: robot-bodies × voxels** (self-collision stays on
the CPU — see §5).

**Parallelization** — a **2-D grid**:
* `blockIdx.x` → collision **bodies** (capsules / boxes / cylinders)
* `blockIdx.y` → **voxels**
* strided loops in both dims handle counts larger than the grid.
* Launch via `cuda::device::GetGridAndBlockSize(num_bodies, num_voxels, &grid, &block)` then
  `Kernel<<<grid, block, 0, stream>>>(...)`.

**Kernels** — one pair per primitive type, in two flavors (boolean vs distance):

| Kernel | Computes | Reduction |
|---|---|---|
| `CheckSphereCapsuleCollisionsOnGpuKernel` | capsule-axis→voxel closest-point dist | `atomicOr(in_collision[voxel])` |
| `ComputeSphereCapsuleCollisionDistancesOnGpuKernel` | + signed distance | `atomicMin(distance[voxel])` |
| `CheckSphereCylinderCollisions…` / `Compute…` | cylinder SDF (`CylinderPointSignedDistanceOnGpu`) | `atomicOr` / `atomicMin` |
| `CheckSphereBoxCollisions…` / `Compute…` | clamp voxel to box bounds → closest point | `atomicOr` / `atomicMin` |
| `CheckBoxSphereCollisionsWithSingleBoxOnGpuKernel` | one box, many poses (roadmap) | `atomicOr(in_collision[pose])` |

**Representative math (capsule–voxel):**
```cuda
point_a = center − (length/2)·z_axis;   point_b = center + (length/2)·z_axis;
t       = clamp(dot(voxel − point_a, ab) / dot(ab, ab), 0, 1);   // ab = point_b − point_a
closest = point_a + t·ab;
collision = ‖closest − voxel‖ < voxel_radius + capsule_radius;
```

**Reductions & the float-atomic trick.** Booleans use `atomicOr` into per-voxel `int` flags.
Distances are stored as **integer micrometers** (`meters·1e6`) so `atomicMin` works (no
float atomics on older CUDA); the host reconverts with `1e-6 · min_element(...)`.

**Memory.** All device buffers are pre-allocated at init (no per-call malloc): packed body
arrays (`gpu_root_t_collision_capsule_`, `…_R_…_z_`, `…_dims_`, box translation/rotation/
dims), `gpu_root_t_voxels_` (≤1M), `gpu_voxels_in_collision_` (int flags),
`gpu_distance_to_voxels_in_micrometers_`. Host↔device via `cuda::memory::CopyCpuToGpu` /
`CopyGpuToCpu`; kernels take an optional `cudaStream_t`; `cudaMemsetAsync` clears flags,
`cudaDeviceSynchronize` before readback.

**Deps (BUILD).** `mmt_cuda_library` on `@eigen` + `@mmt_cuda//mmt/cuda/{device,memory}`.
**No Thrust/CUB** — hand-written kernels and reductions only.

---

## 5. CPU vs GPU paths

* **Self-collision is always CPU** (both paths): brute-force over the pre-built
  `collision_pairs_` list, early-exit on first hit if requested. GPU is *not* used here —
  and the GPU path checks self-collision first so it can skip the voxel kernels entirely if
  the robot is already self-colliding.
* **Voxel-map collision:**
  * *CPU* — exhaustive nested loop `O(N_bodies × N_voxels)` (bodies wrap voxels as
    spheres/pseudo-capsules).
  * *GPU* — stage active bodies → device, launch per-type kernels, reduce flags/distances
    back. Same result, parallelized over the body×voxel grid.

Selection is by caller: QP IK and batched planner checks use the GPU entry points; smaller
queries use the CPU path.

---

## 6. How it plugs into the rest of the stack

* **QP velocity IK** (see control deep-dive §3): `GetCollisionPairsWithinDistance` yields
  near pairs; each contributes a **linear avoidance constraint** built from the signed
  distance and its gradient (the returned **witness points** + **normal** give the distance
  Jacobian). Bounded by a pre-allocated `max_allowed_collision_constraints`; toggled by
  `SetCollisionAvoidanceEnabled`.
* **Motion planners** (RRT/PRM/drive-planner): boolean feasibility along edges via
  `CheckCollisions*`; `CheckRoadmapForCollisionsWithBoxOnGpu` batches a single body across
  many candidate poses (fast base/roadmap screening). Distance is not extracted here (bool
  is cheaper).

---

## 7. Acceleration structures, margins, config

* **No spatial broadphase** (no BVH / spatial hashing of voxels). Instead: a **pre-filtered
  self-collision pair list** (built once via the kinematic model's `FilterCollisions`
  callback), per-body **check/ignore flags** (zero-alloc scratch), a `"IgnoreVoxels"`
  filter group, and a **bounding-sphere early-out** in the GJK boolean path.
* **Safety margin:** uniform `robot_padding` on all primitives.
* **Constants:** `kMaxNumGpuVoxels = 1e6`, distance in micrometers (`kMetersToMicrometers
  = 1e6`), `kEpsilon = 1e-6`; GJK/EPA iteration caps (~50/60) and tolerances (~1e-7).

---

## 8. Notes for a from-scratch build

* **Primitive-only, no mesh collision at runtime** — bodies are capsules/boxes/cylinders,
  environment is a voxel sphere-set. This keeps every query closed-form and GPU-friendly,
  at the cost of conservative geometry (padding compensates).
* **The GPU win is body×voxel breadth**, not clever data structures — brute force + atomics
  scales fine to ~1e6 voxels because each test is O(1) and embarrassingly parallel.
* **Signed distance + witness/normal is the reusable interface** that lets the *same*
  collision service feed both a QP (differentiable constraint) and a sampling planner
  (boolean) — worth copying.
* **Gaps if you need them:** no broadphase, no runtime mesh collision, no continuous
  (swept) collision — feasibility along an edge is checked by **discretely sampling**
  configurations, not a swept volume.

---
*Copyright note: `mmt_zebase` is TRI-proprietary; this file is internal study notes.*
