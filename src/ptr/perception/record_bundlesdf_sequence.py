"""Record a RealSense RGB-D clip in the on-disk layout BundleSDF expects.

BundleSDF (and FoundationPose's model-free setup) reads a *video directory*:

    <out>/
      rgb/    00000.png 00001.png ...   color frames (BGR png, read back via cv2)
      depth/  00000.png 00001.png ...   uint16 depth in MILLIMETERS (0 = invalid)
      masks/  00000.png ...             object masks (see NOTE below)
      cam_K.txt                         3x3 color-stream intrinsics

This script fills rgb/, depth/, and cam_K.txt live from the camera; masks/ is
created empty (fill it in a second step -- see the printout at exit). Depth is
aligned to color and pushed through the SAME resolution-preserving filter chain
as realsense_object_segment.py, so the 1:1 depth<->color pixel map holds.

Controls (in the preview window):
    r     toggle recording on/off (records while ON; frames append across toggles)
    ESC   stop and exit

    python -m ptr.perception.record_bundlesdf_sequence --out ~/scans/bracket_01

NOTE on specular metal: the parts are shiny, so raw RealSense depth holes out on
them. Coat the part with a temporary matte spray (AESUB / developer / foot
powder) BEFORE scanning -- a clean depth clip is the single biggest factor in
whether BundleSDF returns a usable mesh. Move slowly and orbit the part so every
face is seen from several viewpoints.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import cv2
import pyrealsense2 as rs
import yaml

# Same folder as the other realsense_* scripts; reuse their depth-filter chain.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from realsense_object_segment import build_depth_filters, apply_filters  # noqa: E402

REPO_ROOT = HERE.parents[2]                      # .../ptr
DEFAULT_COMMON_CFG = REPO_ROOT / "configs" / "perception" / "rs_common.yaml"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True,
                   help="output video directory (created if missing)")
    p.add_argument("--common-config", default=str(DEFAULT_COMMON_CFG),
                   help="path to the shared RealSense YAML config")
    p.add_argument("--save-every", type=int, default=2,
                   help="save every Nth frame while recording (2 -> ~15 fps)")
    p.add_argument("--no-filter", action="store_true",
                   help="disable depth post-processing filters")
    return p.parse_args()


def make_dirs(out_dir):
    out = Path(out_dir).expanduser()
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    return out


def main():
    args = parse_args()
    out = make_dirs(args.out)

    with open(args.common_config) as f:
        cfg = yaml.safe_load(f)
    stream = cfg["stream"]
    W, H, FPS = stream["width"], stream["height"], stream["fps"]
    color_fmt = getattr(rs.format, stream["color_format"])
    depth_fmt = getattr(rs.format, stream["depth_format"])
    align_stream = getattr(rs.stream, cfg["align_to"])

    filters_cfg = dict(cfg["filters"])
    if args.no_filter:
        filters_cfg["enable"] = False

    # --- RealSense ---------------------------------------------------------
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, color_fmt, FPS)
    config.enable_stream(rs.stream.depth, W, H, depth_fmt, FPS)
    profile = pipeline.start(config)
    align = rs.align(align_stream)
    depth_filters = build_depth_filters(filters_cfg)

    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = (profile.get_stream(rs.stream.color)
            .as_video_stream_profile().get_intrinsics())
    fx, fy, ppx, ppy = intr.fx, intr.fy, intr.ppx, intr.ppy

    # cam_K.txt: 3x3 color intrinsics (depth is aligned to color).
    K = np.array([[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]])
    np.savetxt(out / "cam_K.txt", K, fmt="%.6f")

    # raw z16 units -> meters -> millimeters (BundleSDF reads png/1e3 = meters).
    to_mm = depth_scale * 1000.0
    print(f"Depth filters: {'on' if depth_filters else 'off'} | "
          f"depth_scale={depth_scale} | out={out}")
    print("Press 'r' to start/stop recording, ESC to finish.")

    recording = False
    grabbed = 0          # frames seen since last save (for --save-every)
    saved = 0            # frames written to disk
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            depth_frame = apply_filters(depth_frame, depth_filters)

            color_bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())

            if recording:
                if grabbed % args.save_every == 0:
                    depth_mm = np.clip(
                        depth_raw.astype(np.float32) * to_mm, 0, 65535
                    ).astype(np.uint16)
                    name = f"{saved:05d}.png"
                    cv2.imwrite(str(out / "rgb" / name), color_bgr)
                    cv2.imwrite(str(out / "depth" / name), depth_mm)
                    saved += 1
                grabbed += 1

            # --- preview overlay -------------------------------------------
            overlay = color_bgr.copy()
            status = f"REC {saved} frames" if recording else "paused (press r)"
            color = (0, 0, 255) if recording else (0, 255, 0)
            cv2.putText(overlay, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2)
            cv2.imshow("BundleSDF recorder", overlay)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                       # ESC
                break
            if key == ord("r"):
                recording = not recording
                grabbed = 0

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    print(f"\nSaved {saved} frames to {out}")
    print("Next steps:")
    print(f"  1. Make the FIRST-FRAME mask -> {out}/masks/00000.png")
    print("     (single-channel: 255 on the target part, 0 elsewhere).")
    print("  2. Run BundleSDF, letting its video segmenter propagate that mask:")
    print(f"     python run_custom.py --mode run_video --video_dir {out} \\")
    print(f"       --out_folder {out}/bundlesdf_out --use_segmenter 1 --use_gui 1")


if __name__ == "__main__":
    main()
