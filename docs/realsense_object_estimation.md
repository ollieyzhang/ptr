# Object Pose Estimation in Cluttered Environment

## Problem Setup
We consider online object pose estimation with cameras (realsense D435if / Gige) in cluttered environments. Specifically, we are interested in estimate the pose of an industrial car part on table or industrial assembly set ups.

We aim to explore classical and learning-based pipelines to solve this problem and compare their performances. The segmentation + pose output feeds our online RL (RLPD / hil-serl-style) assembly loop, so it must run live on the camera stream, and ultimately drive grasp-pose generation.

**The hard case that defines the problem:** the parts are **specular, low-texture metal**. That property is why the classical baselines struggle — both of their cues degrade exactly here:
- **Depth** drops out on shiny surfaces, so geometric clustering fragments a single part into several small clusters, or loses it entirely.
- **Color** is unreliable — specular highlights blow the value channel to white, shadowed facets crush it to black, and low-saturation gray overlaps the table, gripper, and neighbouring parts.

Neither hand-tuned cue carries a learned notion of *object identity*. The learning-based pipelines below add strong shape/appearance priors and are driven mostly by **RGB** (robust where depth fails), using RGB-D only to lift a 2D mask to 3D.

## Hardware

| Item | Spec |
|---|---|
| Depth camera | Intel RealSense **D435if** (aligned depth→color) / **GigE** industrial camera |
| GPU | NVIDIA **RTX 5090** (Blackwell, `sm_120`) |
| Target rate | **5 Hz** online pose estimation (200 ms / frame budget) |

**Consequence of the 5 Hz budget.** 200 ms/frame is loose for a 5090 — the GPU is idle most of each window. The winning architecture **decouples a one-time expensive segmentation + pose registration from a cheap steady-state tracker**; only the tracker runs in the 5 Hz loop, while heavy segmentation runs once at init and on lost-track re-acquisition:

```
OFFLINE (once per part):   coat (matte spray) → scan → clean metric mesh
INIT (once / on re-acquire, ~1 s spike — fine):
    RGB ─▶ [segmenter] ─▶ target mask ─▶ FoundationPose.register(mask, depth, mesh, K)
5 Hz LOOP (steady state):
    RGB-D ─▶ FoundationPose.track() ─▶ 6-DoF pose ─▶ grasp
    (re-run INIT only when tracker confidence drops)
```

> **Blackwell build caveat:** the 5090 (`sm_120`) needs CUDA 12.8+ and a PyTorch build with `sm_120` support. FoundationPose's custom CUDA extensions (nvdiffrast + its own ops) must be recompiled against that toolchain — stock prebuilt images often target older arches. SAM2 / GroundingDINO are plain PyTorch and are fine once the torch build is correct.

**Per-frame cost by stage.** Rough numbers on one RTX 5090. "Init only" stages incur a one-time ~1 s spike and do **not** count against the 5 Hz loop.

| Stage | Pipeline / model | Role | Per-frame cost | In 5 Hz loop? |
|---|---|---|---|---|
| Segmentation (classical) | DBSCAN / HSV / hybrid | full-frame target mask | ~10–50 ms (CPU/Open3D) | n/a (baseline) |
| Detect (init) | GroundingDINO | text-prompt → box | ~50–100 ms | init / re-acquire only |
| Segment (init) | SAM2 (image) | box → mask | ~30–50 ms | init / re-acquire only |
| Segment track | SAM2 (video mode) | propagate mask | ~15–30 ms | yes |
| CAD instance seg (init) | CNOS / SAM-6D | identity-aware mask from CAD | ~0.5–2 s | **no** — init only |
| Pose register (init) | FoundationPose (1st frame) | mask+mesh → initial pose | ~0.5–1 s | init only |
| Pose track | FoundationPose tracker | 6-DoF pose per frame | ~5–30 ms (≥30 Hz) | **yes** — workhorse |

## Classical Object Segmentation Methods

### General Pipeline
Deproject -> workspace-box crop -> interative RANSAC plane removal -> 3D lifting/viz

This fixed infrastructure is shared by every classical mode; only the *segmenter* is swapped (`--mode`). The deprojection keeps points in pixel (row-major) order, so a 2D mask selects 3D points 1:1 and vice-versa.

### Geometry-based method: DBSCAN
*Key idea:* after RANSAC removes the table/wall planes, cluster the remaining object points by 3D Euclidean density and return the **largest cluster** as the target. Geometry only — no object identity; "largest" is a proxy for "the part."

```sh
python -m ptr.perception.realsense_object_segment --mode geometry
```

*Results:* _TODO — placeholder._

### Color-based method: HSV
*Key idea:* threshold pixels inside an HSV box (defaults tuned for gray metal: hue open `0–179`, low saturation `S∈[0,60]`, mid value `V∈[60,200]` to separate gray from white/shadow), intersect with the objects mask, then clean up with morphological open/close. Tunable live via trackbars.

```sh
python -m ptr.perception.realsense_object_segment --mode color
```

*Results:* _TODO — placeholder._

### Hybrid: DBSCAN + HSV
*Key idea:* color selects **which** object, geometry gives the **clean shape**. Run the HSV mask and DBSCAN together, pick the cluster containing the most color-matching pixels, and return that *whole* cluster — geometry fills specular holes while color keeps the selection on the right part.

```sh
python -m ptr.perception.realsense_object_segment --mode color_geom
```

*Results:* _TODO — placeholder._

> Overrides for all modes: `--config` / `--common-config` (YAML paths), `--no-filter` (disable depth post-processing filters).

## Learning-based Object Segmentation and Pose Estimation Methods

We do not currently have CAD models. Because the part set is fixed and known, we scan each part once offline (see *Mesh Construction*) to unlock the stronger model-based stack; the model-free path is kept as a same-day fallback.

### Grounded-SAM 2 (no CAD needed)
*Key idea:* GroundingDINO turns a text phrase (e.g. `"metal bracket"`) into a box; SAM2 turns the box into a high-quality mask; SAM2 video mode then **tracks** that mask across frames. RGB-driven, zero training, class-agnostic — the natural drop-in for the `sam2` segmenter slot and the no-CAD init path.

```sh
# TODO — add once tested
```

*Results:* _TODO — placeholder._

### CNOS / SAM-6D (assume CAD)
*Key idea:* render views of the scanned mesh and embed them with DINOv2; SAM proposes all masks in the scene, and each proposal is matched to the CAD templates by embedding similarity — so the target is segmented **by identity**, robust in clutter. SAM-6D carries the same idea straight through to 6-DoF pose. This is the identity-aware init step of the model-based stack.

```sh
# TODO — add once tested
```

*Results:* _TODO — placeholder._

### Mesh Construction: BundleSDF
*Key idea:* build a clean, metric mesh per part **offline, once**. The physics that break segmentation also break scanning, so **coat the part with a temporary matte spray** (e.g. AESUB vanishing spray, developer/anti-glare spray, foot powder) before capture. **BundleSDF** (NVIDIA) reconstructs a mesh *and* recovers pose from a casual RGB-D video captured with the RealSense we already own, and outputs the mesh format FoundationPose consumes. Alternatives: a structured-light desktop scanner + matte spray (cleanest mesh), or photogrammetry (COLMAP / RealityCapture) + matte spray.

```sh
# TODO — add once tested
```

*Results:* _TODO — placeholder._

### Foundation Pose (no CAD assumption)
*Key idea:* given a mask + depth + intrinsics (+ mesh), register an initial 6-DoF pose (~1 s), then **track** it cheaply every frame (≥30 Hz on the 5090) — the workhorse of the 5 Hz loop. Model-based (scanned mesh) is preferred for textureless/symmetric metal and assembly-grade accuracy; a **model-free** mode (a few reference RGB-D frames, no mesh) is the no-CAD fallback.

The full pipeline:

> **Grounded-SAM 2 / SAM-6D for the mask → FoundationPose for pose → grasp-pose generation.**

```sh
# TODO — add once tested
```

*Results:* _TODO — placeholder._

## Code Structure

The live pipeline lives in [`src/ptr/perception/realsense_object_segment.py`](../src/ptr/perception/realsense_object_segment.py). Its design principle: **one stable RGB-D backend, one pluggable segmenter.** You only swap the segmenter while experimenting; everything around it stays fixed.

### Fixed infrastructure (don't touch when experimenting)
1. **Deproject** the aligned depth frame to a point cloud kept in *pixel order* (`deproject`), so a 2D image mask selects 3D points 1:1.
2. **Workspace crop + plane removal** (`remove_table`): crop to a workspace box, then iterative RANSAC removes up to `max_planes` large flat surfaces (table **and** wall), stopping early once the biggest remaining plane is too small to be a surface. Returns `(object_mask, object_idx, object_points)`.
3. **3D lifting + visualization** (`main`): lift the 2D target mask to 3D and draw it in both the cv2 RGB window (contour overlay) and two Open3D windows (objects in real color / blue, target painted red).
4. **Depth filtering** (`build_depth_filters` / `apply_filters`): resolution-preserving librealsense chain — disparity → spatial → temporal → depth → hole-filling (no decimation, which would break the 1:1 depth↔color map).

### The pluggable part — segmenters
Each segmenter is a small class with a duck-typed interface (no base class):
- `__init__(self, mode_cfg, min_object_pts)` — load models / build UI **once**.
- `__call__(self, color_bgr, object_mask, object_idx, object_points) -> (H, W) bool mask` of the target.

Register a new method by writing a class and adding one line to the `SEGMENTERS` dict. Current entries: `geometry` (`GeometrySegmenter`), `color` (`ColorSegmenter`), `color_geom` (`ColorGeomSegmenter`), `sam2` (`SAM2Segmenter`, stub). The learning-based methods above slot in here — same signature, so lifting/viz downstream is unchanged.

### Config
All tunables live in YAML under `configs/perception/`:
- `rs_common.yaml` — shared RealSense camera / stream / filter settings.
- `rs_obj_seg_cfg.yaml` — this script: `roi`, `plane_removal`, `mode`, per-`modes` params, `visualization`.

CLI overrides: `--mode`, `--config`, `--common-config`, `--no-filter`.

*Copyright 2024 Toyota Research Institute.  All rights reserved.*
