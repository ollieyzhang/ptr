#!/usr/bin/env python3
"""Attention maps of a TZKMC visuomotor policy on recorded evaluation videos (the ones written by mmt_online_il_sim_client.py --video_dir).

    libs/genesis_gs_sim/.venv/bin/python src/ptr/training/mmt_online_il_attention.py --ckpt data/il/runs/tzkmc_dp_frozen_30/last.pt --videos a.mp4 b.mp4 --out_dir <folder>

Video layout (960 x 512): head camera 640 x 512 on the left, left wrist 320 x 256 top right, right wrist 320 x 256 bottom right. The wrist panels are the simulator frames at half size, so the policy's crop boxes
(full-frame pixels) are halved and cut from the panels, then resized to the network input size like in training. Compared with training the input is therefore blurrier (half resolution, mp4 compression):
the maps show the pattern, not exact values. Each frame goes through the ResNet18 trunk (layer3 tokens) and the learned-attention pooler (2 queries, softmax over the tokens, ``Pool`` returns it).
Output per video: <name>_attention.mp4 (original video | for each wrist camera: model input, query 1, query 2) and <name>_attention.png (4 evenly spaced frames, one per row). Each map is scaled to its own
maximum; attention shows where the pooler reads, it is not proof of what the policy uses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.training.mmt_online_il import crop_resize, imagenet_normalize  # noqa: E402
from src.ptr.training.mmt_online_il_policy import VisuomotorPolicy  # noqa: E402

PANELS = {"rgb_left_wrist": (640, 0, 960, 256), "rgb_right_wrist": (640, 256, 960, 512)}   # x0, y0, x1, y1 in the 960 x 512 video frame
PANEL_H = 256


@torch.no_grad()
def attention_of(policy: VisuomotorPolicy, cam: str, crop01: np.ndarray) -> np.ndarray:
    """crop01 (3, H, W) in [0, 1] -> (K, gh, gw) attention of the pooler of this camera (summing to 1 per query)."""
    enc = policy.model.encoder.cams[cam]
    x = imagenet_normalize(torch.from_numpy(crop01)[None, None].float().to(policy.dev))[:, 0]
    f = enc.stem(x)
    gh, gw = f.shape[-2:]
    _, att = enc.pool(f.flatten(2).transpose(1, 2) + enc.pos)
    return att[0].float().cpu().numpy().reshape(-1, gh, gw)


def overlay(rgb: np.ndarray, att: np.ndarray) -> np.ndarray:
    heat = cv2.resize(att / max(att.max(), 1e-9), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (0.45 * rgb + 0.55 * color).astype(np.uint8)


def label(img: np.ndarray, text: str, y: int = 14) -> None:
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)


def frame_panels(policy: VisuomotorPolicy, frame_rgb: np.ndarray) -> np.ndarray:
    """One video frame -> (2 camera rows x 3 columns: input, query 1, query 2) as an image of height 2 * PANEL_H."""
    rows = []
    for cam in policy.cams:
        x0, y0, x1, y1 = PANELS[cam]
        panel = frame_rgb[y0:y1, x0:x1]
        roi = [v // 2 for v in policy.crops[cam]["roi"]]
        crop = crop_resize(panel, roi, policy.crops[cam]["hw"])
        att = attention_of(policy, cam, (crop.astype(np.float32) / 255.0).transpose(2, 0, 1))
        w = int(round(PANEL_H * crop.shape[1] / crop.shape[0]))
        tiles = [cv2.resize(crop, (w, PANEL_H), interpolation=cv2.INTER_LINEAR)] + [cv2.resize(overlay(crop, att[q]), (w, PANEL_H)) for q in range(att.shape[0])]
        for tile, name in zip(tiles, [cam.replace("rgb_", ""), "query 1", "query 2"]):
            label(tile, name)
        row = np.concatenate(tiles, 1)
        rows.append(np.pad(row, ((0, 0), (0, 3 * 256 - row.shape[1]), (0, 0))))
    return np.concatenate(rows, 0)


def process(policy: VisuomotorPolicy, video: Path, out_dir: Path) -> None:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not frames or frames[0].shape[:2] != (512, 960):
        raise SystemExit(f"{video}: unexpected video layout {frames[0].shape if frames else 'no frames'}; expected 960 x 512")
    outs = []
    for i, f in enumerate(frames):
        right = frame_panels(policy, f)
        orig = f.copy(); label(orig, f"{video.stem}  t={i / fps:.1f}s", 14)
        outs.append(np.concatenate([orig, right], 1))
    name = video.stem
    h, w = outs[0].shape[:2]
    writer = cv2.VideoWriter(str(out_dir / f"{name}_attention.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for o in outs:
        writer.write(cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
    writer.release()
    idx = np.linspace(0, len(outs) - 1, 4).round().astype(int)
    montage = np.concatenate([outs[i] for i in idx], 0)
    cv2.imwrite(str(out_dir / f"{name}_attention.png"), cv2.cvtColor(montage, cv2.COLOR_RGB2BGR))
    print(f"{video.name}: {len(frames)} frames -> {name}_attention.mp4/.png", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="diffusion run checkpoint (best.pt / last.pt)")
    ap.add_argument("--videos", nargs="+", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    policy = VisuomotorPolicy(args.ckpt, args.device)
    if policy.is_reg:
        raise SystemExit("give a diffusion checkpoint: the regression model reuses that run's encoder")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for v in args.videos:
        process(policy, v, args.out_dir)


if __name__ == "__main__":
    main()
