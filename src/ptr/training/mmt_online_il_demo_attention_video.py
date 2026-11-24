#!/usr/bin/env python3
"""Attention video of collected demos (NPZ episodes of mmt_sim) with the attention layer learned for the reward model, in the layout of src/ptr/rewards/place/attention_video.py.

    <car_assembly python> src/ptr/training/mmt_online_il_demo_attention_video.py --npz_dir ~/mmt-nas-1/yan/<dataset>/npz --episodes 0 1 --out_dir <folder>

Model: the vision-only reward model of the middle object with the frozen ImageNet ResNet18 (data/vision_color_cue/vision_only/resnet18/middle/holeA.pt, holeB.pt): hole A reads the left-wrist crop
[272, 134, 464, 326] (224 x 224), hole B the right-wrist crop [420, 220, 640, 512] (288 x 224), the same crops the visuomotor policy uses. The crops are cut from the full-resolution demo frames
(640 x 512 wrist cameras), exactly as in the reward-model training. Layout (960 x 864): row 1 raw head / left wrist / right wrist with the crop boxes; row 2 the P(hole filled) traces over time of
both heads (left) and the two crops; row 3 the attention (mean of the 2 queries, normalized per frame like the reward videos; peak and peak / uniform in the title). The demos carry no hole labels,
so no label bars are drawn. The reward heads were trained on real-robot images: on simulator frames the attention and P(hole) are a transfer test. Attention is not proof of what a model uses.
Run with the car_assembly conda env (torch + CUDA + the repo's reward code).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.ptr.rewards.place import attention_video as av  # noqa: E402  (drawing helpers, ResNet18 token code)
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel  # noqa: E402

REWARD_DIR = av.V / "vision_only/resnet18/middle"
HOLES = {"A": "rgb_left_wrist", "B": "rgb_right_wrist"}
ROI = {"rgb_left_wrist": av.FULL_A, "rgb_right_wrist": av.B_MID}
PCOL = {"A": (0, 200, 200), "B": (255, 170, 0)}
CW, CH, TB, HDR = av.CW, av.CH, av.TB, av.HDR


def load_demo(npz_dir: Path, ep: int) -> dict:
    files = sorted(npz_dir.glob(f"ep{ep:04d}_t*.npz"))
    if not files:
        raise SystemExit(f"no frames for episode {ep} in {npz_dir}")
    out = {k: [] for k in ("rgb", "rgb_left_wrist", "rgb_right_wrist")}
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            for k in out:
                out[k].append(z[k])
    return {k: np.stack(v) for k, v in out.items()}


def trace_panel(T: int, P: dict, t: int, height: int) -> np.ndarray:
    w = CW
    bg = np.full((height, w, 3), 20, np.uint8); bg[:TB] = (35, 35, 35); av.put(bg, "reward model P(hole filled), vision only", (4, 15), 0.4)
    x0, x1, y0, y1 = 32, w - 8, TB + 22, height - 24
    px = lambda i: int(x0 + (x1 - x0) * i / max(T - 1, 1)); py = lambda p: int(y1 - (y1 - y0) * p)   # noqa: E731
    for p in (0, 0.5, 1.0):
        cv2.line(bg, (x0, py(p)), (x1, py(p)), (70, 70, 70), 1); av.put(bg, f"{p:g}", (4, py(p) + 4), 0.35)
    cv2.line(bg, (x0, py(0.85)), (x1, py(0.85)), (120, 120, 120), 1, cv2.LINE_AA); av.put(bg, "0.85", (x1 - 30, py(0.85) - 3), 0.33, (180, 180, 180))
    for h, p in P.items():
        cv2.polylines(bg, [np.array([[px(i), py(p[i])] for i in range(T)], np.int32)], False, PCOL[h], 1, cv2.LINE_AA)
    cv2.line(bg, (px(t), y0), (px(t), y1), (255, 255, 255), 1)
    for i, h in enumerate("AB"):
        av.put(bg, f"hole {h} ({'left' if h == 'A' else 'right'} wrist) {P[h][t]:.2f}", (4 + 150 * i, height - 8), 0.33, PCOL[h])
    return bg


def process(heads, resnet, npz_dir: Path, ep: int, out_dir: Path, fps: float) -> None:
    d = load_demo(npz_dir, ep)
    T = len(d["rgb"])
    crops, att, P = {}, {}, {}
    for hole, cam in HOLES.items():
        hw = av.VIEW[("resnet18", "middle", hole)][2]
        crops[hole] = [av.resnet_crop(f, ROI[cam], hw) for f in d[cam]]
        tok = torch.from_numpy(av.resnet_tokens(resnet, crops[hole])).to(av.dev).float()
        with torch.no_grad():
            logit, a = heads[hole](None, tok)
        P[hole] = torch.sigmoid(logit).cpu().numpy()
        gh, gw = av.GRID["resnet18"][("middle", hole)]
        att[hole] = [x.mean(0).reshape(gh, gw) for x in a.float().cpu().numpy()]
    rows_h = CH + TB
    W, Ht = 3 * CW, HDR + 3 * rows_h
    path = out_dir / f"demo_ep{ep:04d}_reward_attention.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Ht))
    stills = {}
    for t in range(T):
        canvas = np.zeros((Ht, W, 3), np.uint8); canvas[:HDR] = (25, 25, 25)
        av.put(canvas, f"demo ep{ep:04d}   frame {t}/{T - 1} ({t / fps:.1f} s)   reward-model attention (ResNet18, vision only)", (8, 20), 0.5)
        ims = {"rgb": d["rgb"][t].copy(), "rgb_left_wrist": d["rgb_left_wrist"][t].copy(), "rgb_right_wrist": d["rgb_right_wrist"][t].copy()}
        for cam in HOLES.values():
            x0, y0, x1, y1 = ROI[cam]; cv2.rectangle(ims[cam], (x0, y0), (x1, y1), (255, 255, 0), 2)
        for c, (cam, title) in enumerate([("rgb", "raw head"), ("rgb_left_wrist", "raw left wrist"), ("rgb_right_wrist", "raw right wrist")]):
            canvas[HDR:HDR + rows_h, c * CW:(c + 1) * CW] = av.cell(ims[cam], title)
        canvas[HDR + rows_h:HDR + 3 * rows_h, :CW] = trace_panel(T, P, t, 2 * rows_h)
        for c, hole in enumerate("AB", start=1):
            a = att[hole][t]
            canvas[HDR + rows_h:HDR + 2 * rows_h, c * CW:(c + 1) * CW] = av.cell(crops[hole][t], f"hole {hole} crop ({HOLES[hole].replace('rgb_', '').replace('_', ' ')})")
            canvas[HDR + 2 * rows_h:HDR + 3 * rows_h, c * CW:(c + 1) * CW] = av.cell(
                av.overlay(crops[hole][t], a.reshape(-1), *a.shape), f"{hole} attn peak {a.max():.2f} ({a.max() * a.size:.0f}x), P={P[hole][t]:.2f}")
        writer.write(canvas[:, :, ::-1])
        if t in (T // 5, 2 * T // 5, 3 * T // 5, 4 * T // 5):
            stills[t] = canvas.copy()
    writer.release()
    cv2.imwrite(str(out_dir / f"demo_ep{ep:04d}_reward_attention.png"), np.concatenate([stills[k] for k in sorted(stills)], 0)[:, :, ::-1])
    ratios = {h: round(float(np.mean([a.max() * a.size for a in att[h]])), 1) for h in "AB"}
    print(f"ep{ep:04d}: {T} frames, mean peak/uniform {ratios}, P(hole) at the last frame A {P['A'][-1]:.2f} B {P['B'][-1]:.2f}, max over time A {P['A'].max():.2f} B {P['B'].max():.2f} -> {path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz_dir", required=True, type=Path)
    ap.add_argument("--episodes", nargs="+", required=True, type=int)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=5.0)
    args = ap.parse_args()
    import torchvision
    resnet = torchvision.models.resnet18(); resnet.load_state_dict(torch.load(av.RESNET_WEIGHTS)); resnet = resnet.to(av.dev).eval()
    heads = {}
    for h in "AB":
        m = VisionFtModel(d_in=av.D_IN["resnet18"], use_ft=False).to(av.dev).eval()
        m.load_state_dict(torch.load(REWARD_DIR / f"hole{h}.pt")); heads[h] = m
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ep in args.episodes:
        process(heads, resnet, args.npz_dir.expanduser(), ep, args.out_dir, args.fps)


if __name__ == "__main__":
    main()
