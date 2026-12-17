"""Video helpers shared by the place-task video generators.

OpenCV's ``VideoWriter`` with the ``mp4v`` FourCC writes MPEG-4 Part 2, which is
larger and less widely supported than H.264. ``open_video_writer`` is a drop-in for
``cv2.VideoWriter`` that pipes BGR frames straight into ffmpeg's libx264 (H.264 /
yuv420p / faststart), so no separate conversion step is needed; it falls back to
``cv2.VideoWriter`` (mp4v) with a warning if ffmpeg is missing.
``reencode_h264`` converts an already-written file, for videos made before this.

CLI (convert existing videos in place):
    python src/ptr/rewards/video_utils.py <file.mp4 | dir> [...]
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _is_h264(path: Path) -> bool:
    if shutil.which("ffprobe") is None:
        return False
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    return out.stdout.strip() == "h264"


def reencode_h264(path, crf: int = 20, preset: str = "fast") -> bool:
    """Re-encode ``path`` to H.264 in place. Returns True on success.

    On any failure (no ffmpeg, encode error) the original file is kept and a warning
    is logged, so a video is never lost by this step.
    """
    path = Path(path)
    if shutil.which("ffmpeg") is None:
        logger.warning("ffmpeg not found; %s stays MPEG-4 Part 2 (may not play in "
                       "Ubuntu Videos). Install ffmpeg or re-run later.", path.name)
        return False
    if _is_h264(path):
        return True
    tmp = path.with_name(f".{path.stem}.h264tmp{path.suffix}")
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", preset,
         "-movflags", "+faststart", str(tmp)],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or not tmp.exists():
        logger.warning("H.264 re-encode failed for %s: %s", path.name, res.stderr.strip())
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, path)
    return True


class H264Writer:
    """cv2.VideoWriter-compatible writer that streams BGR frames into ffmpeg/libx264."""

    def __init__(self, path, fps: float, size, crf: int = 20, preset: str = "fast"):
        self.size = (int(size[0]), int(size[1]))  # (width, height), as cv2 takes it
        w, h = self.size
        self._err = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
             "-i", "-", "-an",
             # yuv420p needs even dimensions; pad by at most one pixel if odd.
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
             "-preset", preset, "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE, stderr=self._err,
        )

    def isOpened(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def write(self, frame) -> None:
        w, h = self.size
        if frame.shape[0] != h or frame.shape[1] != w:
            raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, writer is {w}x{h}")
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def release(self) -> None:
        if self._proc is None:
            return
        self._proc.stdin.close()
        rc = self._proc.wait()
        if rc != 0:
            self._err.seek(0)
            logger.error("ffmpeg H.264 encode failed (rc=%d): %s", rc,
                         self._err.read().decode(errors="replace").strip())
        self._err.close()
        self._proc = None


def open_video_writer(path, fps: float, size, fallback_codec: str = "mp4v"):
    """Return an H.264 writer (ffmpeg), else a cv2 ``fallback_codec`` writer."""
    if shutil.which("ffmpeg") is not None:
        return H264Writer(path, fps, size)
    import cv2
    logger.warning("ffmpeg not found; writing %s with cv2 '%s' instead of H.264.",
                   Path(path).name, fallback_codec)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fallback_codec), fps, tuple(size))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        files += sorted(p.glob("*.mp4")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(__doc__)
    ok = 0
    for f in files:
        done = reencode_h264(f)
        ok += done
        print(f"{'ok  ' if done else 'FAIL'} {f}")
    print(f"{ok}/{len(files)} converted")
