"""RealSense D435i capture front-end for the pose-estimation pipeline.

This replaces the entire ``mmt_zebase`` depth-production stack (Basler capture ->
stereo_rectifier -> TensorRT learned-stereo). The D435i computes depth on-device,
so all we need is to pull the aligned depth frame and its pinhole intrinsics via
``pyrealsense2`` and hand them to :func:`ptr.estimation.pose_estimation.segment_point_cloud`.

``pyrealsense2`` is an optional dependency; import errors are raised lazily so the
rest of the estimation package works without a camera attached.
"""

from __future__ import annotations

from typing import Optional


class RealSenseD435i:
    """Thin wrapper around a RealSense depth stream.

    Yields ``(depth, intrinsics)`` where ``depth`` is an (H, W) uint16 array and
    ``intrinsics`` is the dict expected by ``estimate_object_pose`` /
    ``segment_point_cloud`` (keys: ``fx, fy, cx, cy, depth_scale``).

    Note on ``depth_scale``: ``rs2_get_depth_scale`` reports *meters per unit*
    (0.001 for the D435i's millimeter depth). The pose-estimation code expects
    *units per meter* (``Z = depth / depth_scale``), so we invert it here.
    """

    def __init__(self, width: int = 848, height: int = 480, fps: int = 30):
        try:
            import pyrealsense2 as rs  # noqa: F401
        except ImportError as exc:  # pragma: no cover - env dependent.
            raise ImportError(
                "pyrealsense2 is required for RealSense capture. "
                "Install with `pip install pyrealsense2`."
            ) from exc
        self._rs = rs
        self._width = width
        self._height = height
        self._fps = fps
        self._pipeline: Optional[object] = None
        self._align: Optional[object] = None
        self._intrinsics: Optional[dict] = None

    def __enter__(self) -> "RealSenseD435i":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        rs = self._rs
        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(
            rs.stream.depth, self._width, self._height, rs.format.z16, self._fps
        )
        config.enable_stream(
            rs.stream.color, self._width, self._height, rs.format.bgr8, self._fps
        )
        profile = self._pipeline.start(config)

        # Align depth to color so the depth intrinsics match the color frame.
        self._align = rs.align(rs.stream.color)

        depth_sensor = profile.get_device().first_depth_sensor()
        meters_per_unit = depth_sensor.get_depth_scale()  # e.g. 0.001
        units_per_meter = 1.0 / meters_per_unit if meters_per_unit else 1000.0

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self._intrinsics = {
            "fx": intr.fx,
            "fy": intr.fy,
            "cx": intr.ppx,
            "cy": intr.ppy,
            "depth_scale": units_per_meter,
        }

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    @property
    def intrinsics(self) -> dict:
        if self._intrinsics is None:
            raise RuntimeError("Call start() before accessing intrinsics.")
        return self._intrinsics

    def read(self):
        """Grab one aligned depth frame. Returns ``(depth, intrinsics)``.

        ``depth`` is a copied (H, W) uint16 NumPy array; ``intrinsics`` is the
        dict described in the class docstring.
        """
        import numpy as np

        if self._pipeline is None:
            raise RuntimeError("Call start() before read().")
        frames = self._pipeline.wait_for_frames()
        frames = self._align.process(frames)
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            raise RuntimeError("No depth frame received from RealSense.")
        depth = np.asanyarray(depth_frame.get_data()).copy()
        return depth, self.intrinsics
