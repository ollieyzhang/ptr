"""
This script alings the color and depth images, then visualize them via opencv packages.

"""
import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
print("Depth scale:", depth_scale)

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue
        
        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())

        # Convert depth to meters
        depth_m = depth_raw * depth_scale

        # visualize depth 
        depth_vis = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_raw, alpha=0.03),
            cv2.COLORMAP_JET
        )

        cv2.imshow("Aligned RGB", color)
        cv2.imshow("Aligned Depth", depth_vis)

        key = cv2.waitKey(1)
        if key == 27 or key == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()