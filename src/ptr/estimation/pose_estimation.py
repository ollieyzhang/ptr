"""Object 6-DoF pose estimation via exhaustive point-cloud alignment.

Faithful Python/PyTorch port of the C++/CUDA pose-estimation subsystem in
``mmt_zebase`` (``mmt/zebase/modules/pose_estimation/``). It estimates the rigid
transform ``demonstrated_T_current`` that maps a stored *reference* (demonstrated)
object point cloud onto a freshly *observed* point cloud, by brute-force search
over a grid of translation x quaternion-rotation candidates, scoring each with a
truncated-L1 nearest-neighbor distance.

Pipeline (mirrors the original, minus the mmt message bus):

    depth + intrinsics
        -> segment_point_cloud(...)          # port of GetSegmentedPointCloud
        -> DirectExhaustiveSearch.align(...)  # port of the CUDA kernel + search
        -> demonstrated_T_current (4x4)

Original source of truth (port from, do not import):
  - direct_exhaustive_search.cc : candidate generation + argmin + result pose
  - cuda_utils.cu.cc            : TransformPoint / truncated-L1 scoring kernel
  - utils.cc                    : GetSegmentedPointCloud / GetPointCloudEdges

The compute backend is PyTorch (CUDA when available, CPU otherwise). Segmentation
and edge extraction use NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

# Matches cuda_utils.cu.cc:18 (kMaxDistance) and cuda_utils.h:12
# (kMaxNumPointsInSharedMemory).
DEFAULT_MAX_CORRESPONDENCE_DISTANCE = 0.05  # meters, truncated-L1 cap.
DEFAULT_MAX_POINTS = 1024  # per-cloud subsample cap.


# --------------------------------------------------------------------------- #
# Parameters (mirror parameters/pose_estimation.h)
# --------------------------------------------------------------------------- #
@dataclass
class PoseEstimationParams:
    """Search bounds and discretization, mirroring ``parameters::PoseEstimation``.

    Translation ranges are in meters, rotation ranges in radians. Ranges are
    inclusive of the max, matching the ``for (v = min; v <= max; v += disc)``
    loops in ``direct_exhaustive_search.cc``.
    """

    disable_pose_estimation: bool = False
    use_edge_points_only: bool = False

    x_min: float = 0.0
    x_max: float = 0.0
    x_discretization: float = 1.0
    y_min: float = 0.0
    y_max: float = 0.0
    y_discretization: float = 1.0
    z_min: float = 0.0
    z_max: float = 0.0
    z_discretization: float = 1.0

    roll_min: float = 0.0
    roll_max: float = 0.0
    roll_discretization: float = 1.0
    pitch_min: float = 0.0
    pitch_max: float = 0.0
    pitch_discretization: float = 1.0
    yaw_min: float = 0.0
    yaw_max: float = 0.0
    yaw_discretization: float = 1.0

    # Extra knobs exposed from the CUDA constants (fixed in the C++).
    max_correspondence_distance: float = DEFAULT_MAX_CORRESPONDENCE_DISTANCE
    max_points: int = DEFAULT_MAX_POINTS


# --------------------------------------------------------------------------- #
# Quaternion / rotation helpers (w, x, y, z convention, matching common::math)
# --------------------------------------------------------------------------- #
def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Roll/pitch/yaw -> unit quaternion (w, x, y, z).

    Exact port of the half-angle formula in
    ``direct_exhaustive_search.cc:94-107``.
    """
    cr, cp, cy = math.cos(roll / 2), math.cos(pitch / 2), math.cos(yaw / 2)
    sr, sp, sy = math.sin(roll / 2), math.sin(pitch / 2), math.sin(yaw / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return np.array([qw, qx, qy, qz], dtype=np.float64)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Batched (..., 4) unit quaternion (w, x, y, z) -> (..., 3, 3) rotation R(q)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    tx, ty, tz = 2 * x, 2 * y, 2 * z
    twx, twy, twz = tx * w, ty * w, tz * w
    txx, txy, txz = tx * x, ty * x, tz * x
    tyy, tyz, tzz = ty * y, tz * y, tz * z
    r = torch.stack(
        [
            1 - (tyy + tzz), txy - twz, txz + twy,
            txy + twz, 1 - (txx + tzz), tyz - twx,
            txz - twy, tyz + twx, 1 - (txx + tyy),
        ],
        dim=-1,
    )
    return r.reshape(*q.shape[:-1], 3, 3)


# --------------------------------------------------------------------------- #
# Candidate grids (mirror the triple loops in direct_exhaustive_search.cc)
# --------------------------------------------------------------------------- #
def _inclusive_range(lo: float, hi: float, step: float) -> np.ndarray:
    """Replicate ``for (v = lo; v <= hi; v += step)`` (max-inclusive)."""
    if step <= 0:
        raise ValueError(f"discretization must be > 0, got {step}")
    n = int(math.floor((hi - lo) / step + 1e-9)) + 1
    n = max(n, 1)
    return lo + step * np.arange(n, dtype=np.float64)


def build_translation_candidates(p: PoseEstimationParams) -> np.ndarray:
    """(T, 3) grid of xyz translation candidates."""
    xs = _inclusive_range(p.x_min, p.x_max, p.x_discretization)
    ys = _inclusive_range(p.y_min, p.y_max, p.y_discretization)
    zs = _inclusive_range(p.z_min, p.z_max, p.z_discretization)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)


def build_rotation_candidates(p: PoseEstimationParams) -> np.ndarray:
    """(R, 4) grid of quaternion (w, x, y, z) rotation candidates."""
    rolls = _inclusive_range(p.roll_min, p.roll_max, p.roll_discretization)
    pitches = _inclusive_range(p.pitch_min, p.pitch_max, p.pitch_discretization)
    yaws = _inclusive_range(p.yaw_min, p.yaw_max, p.yaw_discretization)
    quats = [
        rpy_to_quaternion(r, pi, y)
        for r in rolls
        for pi in pitches
        for y in yaws
    ]
    return np.stack(quats, axis=0)


# --------------------------------------------------------------------------- #
# Segmentation (port of utils.cc GetSegmentedPointCloud / GetPointCloudEdges)
# --------------------------------------------------------------------------- #
def segment_point_cloud(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
    frame_T_camera_incl: Optional[np.ndarray] = None,
    min_range: Optional[np.ndarray] = None,
    max_range: Optional[np.ndarray] = None,
    frame_T_camera_excl: Optional[np.ndarray] = None,
    min_exclude_range: Optional[np.ndarray] = None,
    max_exclude_range: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Back-project a depth image to a segmented 3D point cloud.

    Vectorized port of ``GetSegmentedPointCloud`` (utils.cc:58-119). For a
    RealSense depth stream the intrinsics come straight from
    ``rs2 depth-stream get_intrinsics()`` and ``depth_scale`` is *units per
    meter* (typically 1000 for millimeter depth -- note this is the reciprocal
    of ``rs2_get_depth_scale``, which reports meters per unit).

    Args:
        depth: (H, W) array of raw depth (uint16-like); 0 means invalid.
        fx, fy, cx, cy: linear pinhole intrinsics of the depth stream.
        depth_scale: divisor mapping raw depth -> meters (Z = depth / depth_scale).
        frame_T_camera_incl: (4, 4) transform placing points in the reference
            (inclusion) frame. Identity -> points stay in camera frame.
        min_range, max_range: (3,) inclusion AABB in the inclusion frame. If
            either is None, no inclusion filter is applied (keep all valid).
        frame_T_camera_excl, min_exclude_range, max_exclude_range: optional
            exclusion AABB (e.g. to drop the robot arm). Points *inside* the
            exclusion box are dropped. If any is None, no exclusion is applied.

    Returns:
        (N, 3) float64 points, expressed in the inclusion frame.
    """
    depth = np.asarray(depth)
    h, w = depth.shape
    frame_T_camera_incl = (
        np.eye(4) if frame_T_camera_incl is None else np.asarray(frame_T_camera_incl)
    )

    us, vs = np.meshgrid(np.arange(w), np.arange(h))  # (H, W)
    z = depth.astype(np.float64) / float(depth_scale)
    valid = depth != 0

    # Linear pinhole back-projection: point = Z * ((u-cx)/fx, (v-cy)/fy, 1).
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    cam_pts = np.stack([x[valid], y[valid], z[valid]], axis=-1)  # (M, 3)
    if cam_pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    incl_pts = _transform_points(frame_T_camera_incl, cam_pts)

    keep = np.ones(incl_pts.shape[0], dtype=bool)
    if min_range is not None and max_range is not None:
        min_range = np.asarray(min_range, dtype=np.float64)
        max_range = np.asarray(max_range, dtype=np.float64)
        # Strict inequalities, matching utils.cc:97-102.
        keep &= np.all(incl_pts > min_range, axis=-1)
        keep &= np.all(incl_pts < max_range, axis=-1)

    if (
        frame_T_camera_excl is not None
        and min_exclude_range is not None
        and max_exclude_range is not None
    ):
        excl_pts = _transform_points(np.asarray(frame_T_camera_excl), cam_pts)
        min_e = np.asarray(min_exclude_range, dtype=np.float64)
        max_e = np.asarray(max_exclude_range, dtype=np.float64)
        # Keep points that fall OUTSIDE the exclusion box (utils.cc:105-110).
        outside = np.any(excl_pts < min_e, axis=-1) | np.any(excl_pts > max_e, axis=-1)
        keep &= outside

    return incl_pts[keep]


def _transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a (4, 4) homogeneous transform to (N, 3) points."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def get_point_cloud_edges(points: np.ndarray) -> np.ndarray:
    """Port of ``GetPointCloudEdges`` (utils.cc:121-183).

    Keeps, per polar-angle bin (atan2(y, x) at 0.5-degree resolution), the point
    of maximum xy-magnitude, then filters to those whose magnitude is near the
    median of neighboring bins.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] == 0:
        return points

    k_angle_to_int = 2
    k_point_range = 10
    k_adjacent_magnitude_threshold = 0.01

    best: dict[int, tuple[float, np.ndarray]] = {}
    for pt in points:
        magnitude = pt[0] * pt[0] + pt[1] * pt[1]
        angle_deg = math.atan2(pt[1], pt[0]) * 180.0 / math.pi
        index = int(k_angle_to_int * angle_deg)  # C-style truncation toward zero.
        prev = best.get(index)
        if prev is None or magnitude > prev[0]:
            best[index] = (magnitude, pt)

    contour = []
    for index, (magnitude, pt) in best.items():
        adjacent = [
            best[index + ii][0]
            for ii in range(-k_point_range, k_point_range + 1)
            if ii != 0 and (index + ii) in best
        ]
        if not adjacent:
            continue
        adjacent.sort()
        median = adjacent[len(adjacent) // 2]
        if abs(magnitude - median) < k_adjacent_magnitude_threshold:
            contour.append(pt)
    return np.asarray(contour, dtype=np.float64) if contour else np.zeros((0, 3))


# --------------------------------------------------------------------------- #
# Exhaustive search (port of DirectExhaustiveSearch + the CUDA kernel)
# --------------------------------------------------------------------------- #
class DirectExhaustiveSearch:
    """Brute-force 6-DoF alignment of an observed cloud to a reference cloud.

    Port of ``DirectExhaustiveSearch`` (direct_exhaustive_search.cc) and its CUDA
    kernel (cuda_utils.cu.cc). Candidate grids are built once at construction;
    point clouds are loaded per request; ``align`` runs the search.
    """

    def __init__(
        self,
        params: PoseEstimationParams,
        device: Optional[str] = None,
        translation_chunk: Optional[int] = None,
    ):
        self.params = params
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_distance = float(params.max_correspondence_distance)
        self.max_points = int(params.max_points)
        self.use_edge_points_only = params.use_edge_points_only
        self._translation_chunk = translation_chunk

        translations = build_translation_candidates(params)  # (T, 3)
        quats = build_rotation_candidates(params)  # (R, 4)
        self.translations = torch.as_tensor(
            translations, dtype=torch.float32, device=self.device
        )
        self.quaternions = torch.as_tensor(
            quats, dtype=torch.float32, device=self.device
        )
        # Precompute inverse rotations R^{-1}(q) = R(q)^T used by TransformPoint.
        self._rot_inv = quaternion_to_matrix(self.quaternions).transpose(-1, -2)

        self._reference: Optional[torch.Tensor] = None
        self._observation: Optional[torch.Tensor] = None

    def _prepare(self, points: np.ndarray) -> torch.Tensor:
        pts = np.asarray(points, dtype=np.float64)
        if self.use_edge_points_only:
            pts = get_point_cloud_edges(pts)
        if pts.shape[0] > self.max_points:
            # Random subsample, mirroring SubsamplePoints (random_shuffle + take N).
            idx = np.random.permutation(pts.shape[0])[: self.max_points]
            pts = pts[idx]
        return torch.as_tensor(pts, dtype=torch.float32, device=self.device)

    def load_reference_point_cloud(self, reference: np.ndarray) -> None:
        self._reference = self._prepare(reference)

    def load_observation_point_cloud(self, observation: np.ndarray) -> None:
        self._observation = self._prepare(observation)

    def _auto_chunk(self, num_obs: int, num_ref: int) -> int:
        if self._translation_chunk is not None:
            return max(1, self._translation_chunk)
        # Cap the (chunk, obs, ref) work tensor to ~2e7 elements per step.
        budget = 20_000_000
        per_translation = max(num_obs * num_ref, 1)
        return max(1, min(self.translations.shape[0], budget // per_translation))

    @torch.no_grad()
    def align(self) -> np.ndarray:
        """Return ``demonstrated_T_current`` as a (4, 4) float64 matrix.

        Applying the result to demonstrated (reference) points maps them onto the
        observed points: ``p_obs = R(q) @ p_dem + R(q) @ t`` (see the derivation
        in direct_exhaustive_search.cc:330-334).
        """
        if self._reference is None or self._observation is None:
            raise RuntimeError("Load both reference and observation point clouds first.")

        ref = self._reference  # (Nr, 3)
        obs = self._observation  # (No, 3)
        num_ref, num_obs = ref.shape[0], obs.shape[0]
        chunk = self._auto_chunk(num_obs, num_ref)

        best_dist = math.inf
        best_r = 0
        best_t = 0

        # Loop over rotation candidates; for each, rotate the observation once
        # (R^{-1}(q) @ p_obs), then sweep translation candidates in chunks.
        for r in range(self.quaternions.shape[0]):
            rotated = obs @ self._rot_inv[r].T  # (No, 3): R^{-1}(q) applied per point.
            for t0 in range(0, self.translations.shape[0], chunk):
                t_chunk = self.translations[t0 : t0 + chunk]  # (Tc, 3)
                # transformed = R^{-1}(q) @ p_obs - t   (cuda_utils TransformPoint).
                transformed = rotated.unsqueeze(0) - t_chunk.unsqueeze(1)  # (Tc,No,3)
                # Truncated-L1 nearest-reference distance, summed over observations.
                l1 = torch.cdist(
                    transformed, ref.unsqueeze(0).expand(transformed.shape[0], -1, -1), p=1
                )  # (Tc, No, Nr)
                nn = l1.min(dim=2).values.clamp(max=self.max_distance)  # (Tc, No)
                totals = nn.sum(dim=1)  # (Tc,)

                local_min, local_idx = torch.min(totals, dim=0)
                if local_min.item() < best_dist:
                    best_dist = local_min.item()
                    best_r = r
                    best_t = t0 + int(local_idx.item())

        q = self.quaternions[best_r].detach().cpu()
        t = self.translations[best_t].detach().cpu()
        rot = quaternion_to_matrix(q).numpy().astype(np.float64)  # R(q)
        translation = rot @ t.numpy().astype(np.float64)  # R(q) @ t

        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rot
        pose[:3, 3] = translation
        return pose


# --------------------------------------------------------------------------- #
# Convenience entry point
# --------------------------------------------------------------------------- #
def estimate_object_pose(
    depth: np.ndarray,
    intrinsics: dict,
    reference_point_cloud: np.ndarray,
    params: PoseEstimationParams,
    frame_T_camera_incl: Optional[np.ndarray] = None,
    min_range: Optional[np.ndarray] = None,
    max_range: Optional[np.ndarray] = None,
    frame_T_camera_excl: Optional[np.ndarray] = None,
    min_exclude_range: Optional[np.ndarray] = None,
    max_exclude_range: Optional[np.ndarray] = None,
    device: Optional[str] = None,
) -> Optional[np.ndarray]:
    """End-to-end: depth image -> segmented cloud -> aligned pose delta.

    ``intrinsics`` is a dict with keys ``fx, fy, cx, cy, depth_scale``. Returns
    ``demonstrated_T_current`` (4x4) or ``None`` if disabled / too few observed
    points (mirroring the <1/4 guard in pose_estimation_module.cc:79).
    """
    if params.disable_pose_estimation:
        return None

    observed = segment_point_cloud(
        depth,
        fx=intrinsics["fx"],
        fy=intrinsics["fy"],
        cx=intrinsics["cx"],
        cy=intrinsics["cy"],
        depth_scale=intrinsics["depth_scale"],
        frame_T_camera_incl=frame_T_camera_incl,
        min_range=min_range,
        max_range=max_range,
        frame_T_camera_excl=frame_T_camera_excl,
        min_exclude_range=min_exclude_range,
        max_exclude_range=max_exclude_range,
    )
    reference = np.asarray(reference_point_cloud, dtype=np.float64)
    if observed.shape[0] < reference.shape[0] / 4:
        return None

    search = DirectExhaustiveSearch(params, device=device)
    search.load_observation_point_cloud(observed)
    search.load_reference_point_cloud(reference)
    return search.align()
