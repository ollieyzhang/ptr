"""Live RealSense pipeline: table objects -> target segmentation -> RGB + 3D view.

Fixed infrastructure (don't touch when experimenting):
  1. Deproject the aligned depth frame to a point cloud that stays in *pixel
     order*, so a 2D image mask selects 3D points 1:1 (and vice versa).
  2. Crop to a workspace box + remove the table plane (RANSAC)  -> "objects".
  3. Lift a 2D target mask to 3D, then draw it in BOTH the cv2 RGB window
     (contour overlay) and the Open3D window (points painted red).

The one thing you swap while learning is the *segmenter*: each is a small class
whose __call__ returns a boolean (H, W) mask of the target. Pick one at runtime
with `--mode`; register a new one by adding a class + a line in SEGMENTERS.
  - geometry: largest DBSCAN cluster among the objects.
  - color:    HSV threshold (tune live with the trackbars).
  - sam2:     stub -- load a model in __init__, run it in __call__.

    python -m ptr.perception.realsense_object_segment --mode color
"""

import argparse
from path_config import absjoin, PROJECT_ROOT

import numpy as np
import open3d as o3d
import cv2
import pyrealsense2 as rs
import yaml

# --------------------------------------------------------------------------- #
# Config files (all tunables live here; override paths on the CLI)
#   rs_common.yaml     -- shared RealSense camera/stream/filter settings
#   rs_obj_seg_cfg.yaml -- this script: roi, plane removal, modes, viz
# --------------------------------------------------------------------------- #
CFG_DIR = absjoin(PROJECT_ROOT, "configs", "perception")
DEFAULT_COMMON_CFG = absjoin(CFG_DIR, "rs_common.yaml")
DEFAULT_OBJ_CFG = absjoin(CFG_DIR, "rs_obj_seg_cfg.yaml")


def load_config(common_path, obj_path):
    """Load and merge the shared + script-specific YAML configs.

    Top-level keys are disjoint (common: stream/align_to/depth/filters;
    obj_seg: roi/plane_removal/mode/modes/visualization), so a plain merge is
    unambiguous.
    """
    with open(common_path) as f:
        common = yaml.safe_load(f)
    with open(obj_path) as f:
        obj = yaml.safe_load(f)
    return {**common, **obj}


# --------------------------------------------------------------------------- #
# Target segmenters -- THE PLUGGABLE PART
#
# Interface (duck-typed, no base class needed):
#   __init__(self, args)   -- load models / build UI ONCE.
#   __call__(self, color_bgr, object_mask, object_idx, object_points)
#       -> boolean (H, W) mask of the target.
#         color_bgr:     (H, W, 3) uint8 BGR image.
#         object_mask:   (H, W) bool, True where a point survived table removal.
#         object_idx:    (N,) int, flat pixel index (row-major) of each object pt.
#         object_points: (N, 3) float, camera-frame xyz of each object pt.
# --------------------------------------------------------------------------- #
class GeometrySegmenter:
    """Largest DBSCAN cluster among the table objects."""

    def __init__(self, mode_cfg, min_object_pts):
        self.eps = mode_cfg["dbscan_eps"]
        self.min_pts = mode_cfg["dbscan_min_pts"]
        self.min_object_pts = min_object_pts

    def __call__(self, color_bgr, object_mask, object_idx, object_points):
        h, w = object_mask.shape
        target = np.zeros((h, w), dtype=bool)
        if len(object_points) < self.min_object_pts:
            return target
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(object_points)
        labels = np.asarray(
            pcd.cluster_dbscan(eps=self.eps, min_points=self.min_pts))
        if labels.size == 0 or labels.max() < 0:
            return target
        biggest = np.bincount(labels[labels >= 0]).argmax()
        target.ravel()[object_idx[labels == biggest]] = True   # -> pixels
        return target


class ColorSegmenter:
    """HSV threshold, intersected with the objects mask. Live trackbars.

    Defaults target METALLIC/gray parts: metal is achromatic, so hue is
    irrelevant and the discriminating cue is LOW saturation. We therefore open
    hue fully (0-179) and keep saturation low (S in [0, 60]) to catch
    gray/silver. Both white and gray are low-saturation, so VALUE separates
    them: white is near-max brightness, gray metal is mid. We keep V in
    [60, 200] -- the upper cap drops white; the lower drops dark shadows.
    Tune live.
    """

    WIN = "HSV"

    def __init__(self, mode_cfg, min_object_pts=0):
        # Initial trackbar positions come from the YAML hsv_lo / hsv_hi.
        lo, hi = mode_cfg["hsv_lo"], mode_cfg["hsv_hi"]
        bars = [("H lo", lo[0], 179), ("H hi", hi[0], 179),
                ("S lo", lo[1], 255), ("S hi", hi[1], 255),
                ("V lo", lo[2], 255), ("V hi", hi[2], 255)]
        cv2.namedWindow(self.WIN)
        for name, init, mx in bars:
            cv2.createTrackbar(name, self.WIN, init, mx, lambda _v: None)

    def _bounds(self):
        g = lambda n: cv2.getTrackbarPos(n, self.WIN)
        lo = np.array([g("H lo"), g("S lo"), g("V lo")])
        hi = np.array([g("H hi"), g("S hi"), g("V hi")])
        return lo, hi

    def __call__(self, color_bgr, object_mask, object_idx, object_points):
        lo, hi = self._bounds()
        hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
        m = (cv2.inRange(hsv, lo, hi).astype(bool) & object_mask).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m.astype(bool)


class ColorGeomSegmenter:
    """Color decides WHICH object; geometry (DBSCAN) gives the CLEAN shape.

    1. Run the HSV color mask (ColorSegmenter) over the objects.
    2. Cluster the object points with DBSCAN.
    3. Pick the cluster containing the MOST color-matching pixels, and return
       that WHOLE cluster -- so the geometry fills specular holes where the
       color match dropped out, while color keeps us on the right object.
    """

    def __init__(self, mode_cfg, min_object_pts):
        self.color = ColorSegmenter(mode_cfg)    # reuses the HSV trackbars
        self.eps = mode_cfg["dbscan_eps"]
        self.min_pts = mode_cfg["dbscan_min_pts"]
        self.min_object_pts = min_object_pts

    def __call__(self, color_bgr, object_mask, object_idx, object_points):
        h, w = object_mask.shape
        target = np.zeros((h, w), dtype=bool)
        if len(object_points) < self.min_object_pts:
            return target

        color_mask = self.color(color_bgr, object_mask, object_idx, object_points)

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(object_points)
        labels = np.asarray(
            pcd.cluster_dbscan(eps=self.eps, min_points=self.min_pts))
        if labels.size == 0 or labels.max() < 0:
            return target

        # For each object point: is its pixel the target color?
        pt_is_color = color_mask.reshape(-1)[object_idx]
        valid = labels >= 0
        # Weighted count of color pixels per cluster; pick the richest cluster.
        counts = np.bincount(labels[valid], weights=pt_is_color[valid],
                             minlength=labels.max() + 1)
        if counts.max() == 0:                    # no cluster matched the color
            return target
        best = counts.argmax()
        target.ravel()[object_idx[labels == best]] = True
        return target


class SAM2Segmenter:
    """Stub: load the model in __init__, run it per frame in __call__.

    The signature is identical, so table removal / 3D lifting / visualization
    downstream do not change. Fill in the two marked spots.
    """

    def __init__(self, mode_cfg, min_object_pts):
        raise NotImplementedError(
            "SAM2 not wired yet. In __init__ load the predictor once, e.g.:\n"
            "  from sam2.build_sam import build_sam2\n"
            "  from sam2.sam2_image_predictor import SAM2ImagePredictor\n"
            "  self.predictor = SAM2ImagePredictor(build_sam2(cfg, ckpt))\n"
            "then in __call__ set the image, prompt, and return mask (H, W) bool."
        )

    def __call__(self, color_bgr, object_mask, object_idx, object_points):
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(color_rgb)                 # <-- per frame
        masks, _, _ = self.predictor.predict(...)           # <-- your prompt
        return masks[0].astype(bool) & object_mask


# name -> class. Add a method by writing a class and one line here.
SEGMENTERS = {
    "geometry": GeometrySegmenter,
    "color": ColorSegmenter,
    "color_geom": ColorGeomSegmenter,
    "sam2": SAM2Segmenter,
}


# --------------------------------------------------------------------------- #
# Fixed infrastructure
# --------------------------------------------------------------------------- #
def build_depth_filters(filters_cfg):
    """Ordered librealsense post-processing filters for the depth frame.

    Chain: disparity -> spatial -> temporal -> depth -> hole-filling. Spatial
    and temporal run in the DISPARITY domain (Intel's recommendation), so we
    convert to disparity first and back afterwards.

    NOTE: no decimation filter -- it halves the depth resolution, which would
    break the 1:1 depth<->color pixel map this whole pipeline relies on. Every
    filter here preserves resolution.
    """
    if not filters_cfg.get("enable", True):
        return []

    sp, tp = filters_cfg["spatial"], filters_cfg["temporal"]
    spatial = rs.spatial_filter()
    spatial.set_option(rs.option.filter_magnitude, sp["magnitude"])
    spatial.set_option(rs.option.filter_smooth_alpha, sp["alpha"])
    spatial.set_option(rs.option.filter_smooth_delta, sp["delta"])

    temporal = rs.temporal_filter()
    temporal.set_option(rs.option.filter_smooth_alpha, tp["alpha"])
    temporal.set_option(rs.option.filter_smooth_delta, tp["delta"])

    hole = rs.hole_filling_filter()
    hole.set_option(rs.option.holes_fill, filters_cfg["hole_fill"])

    return [rs.disparity_transform(True),      # depth -> disparity
            spatial,
            temporal,
            rs.disparity_transform(False),     # disparity -> depth
            hole]


def apply_filters(depth_frame, filters):
    """Run the depth frame through the filter chain, in order."""
    for f in filters:
        depth_frame = f.process(depth_frame)
    return depth_frame


def deproject(depth_raw, color_rgb, depth_scale, fx, fy, ppx, ppy, depth_trunc):
    """Vectorized deprojection. Returns full-grid points/colors + valid mask.

    Points are in pixel (row-major) order so image masks index them directly.
    """
    h, w = depth_raw.shape
    z = depth_raw.astype(np.float32) * depth_scale           # -> meters
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - ppx) * z / fx
    y = (v - ppy) * z / fy
    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors = (color_rgb.reshape(-1, 3).astype(np.float32) / 255.0)
    valid = (z > 0) & (z < depth_trunc)
    return points, colors, valid.reshape(-1)


def remove_table(points, valid_flat, roi_min, roi_max, plane_cfg):
    """Iterative RANSAC plane removal inside the workspace box.

    Removes up to plane_cfg['max_planes'] large flat surfaces (table AND wall),
    stopping early once the biggest remaining plane is too small to be a surface.

    Returns (object_mask_flat, object_idx, object_points).
    """
    min_object_pts = plane_cfg["min_object_pts"]
    idx = np.where(valid_flat)[0]
    pts = points[idx]

    inside = np.all((pts >= roi_min) & (pts <= roi_max), axis=1)
    idx, pts = idx[inside], pts[inside]
    if len(pts) < min_object_pts:
        return np.zeros(len(points), bool), idx[:0], pts[:0]

    keep = np.ones(len(pts), bool)          # points not yet assigned to a plane
    for _ in range(plane_cfg["max_planes"]):
        cur = np.where(keep)[0]             # positions into pts still in play
        if len(cur) < min_object_pts:
            break
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts[cur])
        _, inliers = pcd.segment_plane(
            distance_threshold=plane_cfg["plane_dist"], ransac_n=3,
            num_iterations=200
        )
        # Stop if the largest remaining plane is too small -> it's objects,
        # not a table/wall. Don't eat it.
        if len(inliers) < plane_cfg["plane_min_ratio"] * len(cur):
            break
        keep[cur[inliers]] = False          # map back to pts, drop the plane

    object_idx = idx[keep]
    object_points = pts[keep]
    object_mask_flat = np.zeros(len(points), bool)
    object_mask_flat[object_idx] = True
    return object_mask_flat, object_idx, object_points

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(DEFAULT_OBJ_CFG),
                   help="path to the obj-seg YAML config")
    p.add_argument("--common-config", default=str(DEFAULT_COMMON_CFG),
                   help="path to the shared RealSense YAML config")
    # Handy runtime overrides (everything else lives in the YAMLs).
    p.add_argument("--mode", choices=SEGMENTERS, default=None,
                   help="override the mode set in the config")
    p.add_argument("--no-filter", action="store_true",
                   help="override: disable depth post-processing filters")
    return p.parse_args()

def main():
    args = parse_args()
    cfg = load_config(args.common_config, args.config)

    # --- unpack config -----------------------------------------------------
    stream = cfg["stream"]
    W, H, FPS = stream["width"], stream["height"], stream["fps"]
    color_fmt = getattr(rs.format, stream["color_format"])
    depth_fmt = getattr(rs.format, stream["depth_format"])
    align_stream = getattr(rs.stream, cfg["align_to"])
    depth_trunc = cfg["depth"]["trunc"]
    roi_min = np.array(cfg["roi"]["min"], dtype=np.float32)
    roi_max = np.array(cfg["roi"]["max"], dtype=np.float32)
    plane_cfg = cfg["plane_removal"]
    vw, vh = cfg["visualization"]["window_width"], cfg["visualization"]["window_height"]

    filters_cfg = dict(cfg["filters"])
    if args.no_filter:
        filters_cfg["enable"] = False

    mode = args.mode or cfg["mode"]             # CLI overrides the YAML
    segmenter = SEGMENTERS[mode](              # loads model / builds UI ONCE
        cfg["modes"][mode], plane_cfg["min_object_pts"])
    print(f"Mode: {mode}")

    # --- RealSense ---------------------------------------------------------
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, color_fmt, FPS)
    config.enable_stream(rs.stream.depth, W, H, depth_fmt, FPS)
    profile = pipeline.start(config)
    align = rs.align(align_stream)
    depth_filters = build_depth_filters(filters_cfg)
    print(f"Depth filters: {'on' if depth_filters else 'off'}")

    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = (profile.get_stream(rs.stream.color)
            .as_video_stream_profile().get_intrinsics())
    fx, fy, ppx, ppy = intr.fx, intr.fy, intr.ppx, intr.ppy
    print("Depth scale:", depth_scale)

    vis = o3d.visualization.Visualizer()
    vis.create_window("Objects + target", width=vw, height=vh, left=0)
    scene = o3d.geometry.PointCloud()
    vis.add_geometry(scene)

    # Second window: objects in blue, target in red.
    vis_seg = o3d.visualization.Visualizer()
    vis_seg.create_window("Segmentation (blue/red)", width=vw, height=vh,
                          left=vw + 10)
    scene_seg = o3d.geometry.PointCloud()
    vis_seg.add_geometry(scene_seg)
    first = True

    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            # Denoise the (aligned, full-res) depth frame before deprojecting.
            depth_frame = apply_filters(depth_frame, depth_filters)

            color_bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

            # 1. deproject (pixel-ordered)  2. table removal  3. target
            points, colors, valid = deproject(
                depth_raw, color_rgb, depth_scale, fx, fy, ppx, ppy, depth_trunc)
            object_mask, object_idx, object_points = remove_table(
                points, valid, roi_min, roi_max, plane_cfg)

            target_2d = segmenter(
                color_bgr, object_mask.reshape(H, W), object_idx, object_points)
            target_flat = target_2d.reshape(-1) & object_mask

            # --- Open3D: objects in real color, target painted red ---------
            # RealSense optical frame is +X right, +Y DOWN, +Z forward; Open3D's
            # viewer wants +Y up. Rotate 180 deg about X (negate Y and Z) so the
            # cloud reads the same way up as the RGB image. Display-only: the
            # segmentation geometry keeps working in the true camera frame.
            disp_pts = points[object_idx] * np.array([1.0, -1.0, -1.0])
            disp_col = colors[object_idx].copy()
            is_tgt = target_flat[object_idx]
            disp_col[is_tgt] = [1.0, 0.0, 0.0]
            # Segmentation window: objects blue, target red (same points).
            seg_col = np.tile([0.0, 0.0, 1.0], (len(disp_pts), 1))
            seg_col[is_tgt] = [1.0, 0.0, 0.0]
            if len(disp_pts):
                scene.points = o3d.utility.Vector3dVector(disp_pts)
                scene.colors = o3d.utility.Vector3dVector(disp_col)
                scene_seg.points = o3d.utility.Vector3dVector(disp_pts)
                scene_seg.colors = o3d.utility.Vector3dVector(seg_col)
                if first:
                    vis.reset_view_point(True)
                    vis_seg.reset_view_point(True)
                    first = False
                vis.update_geometry(scene)
                vis_seg.update_geometry(scene_seg)
            vis.poll_events()
            vis.update_renderer()
            # Mirror window 1's camera onto window 2 so both show the same view.
            # (Each window has its own viewpoint; drag window 1 to orbit both.)
            cam = vis.get_view_control().convert_to_pinhole_camera_parameters()
            vis_seg.get_view_control().convert_from_pinhole_camera_parameters(cam)
            vis_seg.poll_events()
            vis_seg.update_renderer()

            # --- cv2: RGB with target contour ------------------------------
            overlay = color_bgr.copy()
            tgt_u8 = (target_2d.astype(np.uint8) * 255)
            contours, _ = cv2.findContours(
                tgt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
            overlay[target_flat.reshape(H, W)] = (
                0.5 * overlay[target_flat.reshape(H, W)] + 0.5 * np.array([0, 0, 255])
            ).astype(np.uint8)
            cv2.imshow("RGB + target", overlay)
            if cv2.waitKey(1) == 27:            # Esc
                break

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        vis.destroy_window()
        vis_seg.destroy_window()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
