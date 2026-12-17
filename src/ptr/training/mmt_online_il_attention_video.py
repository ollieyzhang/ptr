#!/usr/bin/env python3
"""Attention video of recorded simulator evaluation episodes, in the layout of src/ptr/rewards/place/attention_video.py (images/attention_maps/videos/), for TWO attention modules side by side:
the one trained inside the diffusion policy and the one trained for the reward model (frozen ResNet18, vision-only, middle object, hole A = left wrist, hole B = right wrist).

    <car_assembly python> src/ptr/training/mmt_online_il_attention_video.py --ckpt data/il/runs/tzkmc_dp_frozen_30/last.pt --videos a.mp4 b.mp4 --out_dir <folder>

Input: the videos written by ``mmt_online_il_sim_client.py --video_dir`` (960 x 512: head 640 x 512 | left wrist 320 x 256 over right wrist 320 x 256; the wrist panels are half-size simulator frames).
Output (1280 x 864) per episode: row 1 raw head / left wrist / right wrist (crop box drawn; the policy and the reward model use the same boxes) + the reward model's P(hole filled) over time (vision-only heads,
ResNet18); row 2 the crops each module sees (policy left, policy right, reward hole A, reward hole B); row 3 their attention (mean of the 2 queries, normalized per frame like the reward videos; peak and
peak / uniform in the title). Crops are cut from the half-size panels (boxes halved), so the module inputs are blurrier than in training; the maps show the pattern, not exact values.
The reward model was trained on real-robot images, so on simulator frames its attention and P(hole) are a transfer test, not a measurement of the real task. Attention is not proof of what the policy uses.
Run with the car_assembly conda env (needs torch + CUDA + the repo's reward code).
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

from src.ptr.rewards.place import attention_video as av  # noqa: E402  (reward-model drawing helpers and ResNet18 token code)
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel  # noqa: E402
from src.ptr.training.mmt_online_il import crop_resize  # noqa: E402
from src.ptr.training.mmt_online_il_attention import PANELS, attention_of  # noqa: E402
from src.ptr.training.mmt_online_il_policy import VisuomotorPolicy  # noqa: E402

REWARD_DIR = av.V / "vision_only/resnet18/middle"
REWARD_VIEW = {"A": "rgb_left_wrist", "B": "rgb_right_wrist"}          # av.VIEW[("resnet18", "middle", hole)]
CW, CH, TB, HDR = av.CW, av.CH, av.TB, av.HDR
PCOL = {"A": (0, 200, 200), "B": (255, 170, 0)}


def read_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not frames or frames[0].shape[:2] != (512, 960):
        raise SystemExit(f"{path}: unexpected layout {frames[0].shape if frames else 'no frames'}; expected 960 x 512")
    return frames, fps


def panel(frames, cam):
    x0, y0, x1, y1 = PANELS[cam]
    return [f[y0:y1, x0:x1] for f in frames]


def reward_heads():
    heads = {}
    for hole in "AB":
        m = VisionFtModel(d_in=av.D_IN["resnet18"], use_ft=False).to(av.dev).eval()
        m.load_state_dict(torch.load(REWARD_DIR / f"hole{hole}.pt"))
        heads[hole] = m
    return heads


def trace_background(T, fps, P):
    bg = np.full((CH + TB, CW, 3), 20, np.uint8); bg[:TB] = (35, 35, 35); av.put(bg, "reward model P(hole filled), vision only", (4, 15), 0.4)
    x0, x1, y0, y1 = 32, CW - 8, TB + 22, CH + TB - 20
    px = lambda t: int(x0 + (x1 - x0) * t / max(T - 1, 1)); py = lambda p: int(y1 - (y1 - y0) * p)   # noqa: E731
    for p in (0, 0.5, 1.0):
        cv2.line(bg, (x0, py(p)), (x1, py(p)), (70, 70, 70), 1); av.put(bg, f"{p:g}", (4, py(p) + 4), 0.35)
    cv2.line(bg, (x0, py(0.85)), (x1, py(0.85)), (120, 120, 120), 1, cv2.LINE_AA); av.put(bg, "0.85", (x1 - 30, py(0.85) - 3), 0.33, (180, 180, 180))
    for h, p in P.items():
        cv2.polylines(bg, [np.array([[px(t), py(p[t])] for t in range(T)], np.int32)], False, PCOL[h], 1, cv2.LINE_AA)
    av.put(bg, f"time (s), {T / fps:.0f} s total", (x0, CH + TB - 6), 0.33, (180, 180, 180))
    return bg, px


def process(policy, heads, models, video: Path, out_dir: Path) -> None:
    frames, fps = read_video(video)
    T = len(frames)
    cams = {cam: panel(frames, cam) for cam in PANELS}
    rois = {cam: [v // 2 for v in policy.crops[cam]["roi"]] for cam in policy.cams}
    # policy module: its own crops and attention
    pol_crops, pol_att = {}, {}
    for cam in policy.cams:
        pol_crops[cam] = [crop_resize(p, rois[cam], policy.crops[cam]["hw"]) for p in cams[cam]]
        pol_att[cam] = [attention_of(policy, cam, (c.astype(np.float32) / 255.0).transpose(2, 0, 1)).mean(0) for c in pol_crops[cam]]
    # reward module: ImageNet ResNet18 layer3 tokens -> vision-only attention head (GRU over the whole video)
    rw_crops, rw_att, P = {}, {}, {}
    for hole, cam in REWARD_VIEW.items():
        hw = av.VIEW[("resnet18", "middle", hole)][2]
        rw_crops[hole] = [av.resnet_crop(p, rois[cam], hw) for p in cams[cam]]
        tok = torch.from_numpy(av.resnet_tokens(models, rw_crops[hole])).to(av.dev).float()
        with torch.no_grad():
            logit, att = heads[hole](None, tok)
        P[hole] = torch.sigmoid(logit).cpu().numpy()
        gh, gw = av.GRID["resnet18"][("middle", hole)]
        rw_att[hole] = [a.mean(0).reshape(gh, gw) for a in att.float().cpu().numpy()]
    bg, px = trace_background(T, fps, P)
    names = {"rgb_left_wrist": "left wrist", "rgb_right_wrist": "right wrist"}
    W, Ht = 4 * CW, HDR + 3 * (CH + TB)
    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_attention.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Ht))
    mid = {}
    for t in range(T):
        canvas = np.zeros((Ht, W, 3), np.uint8); canvas[:HDR] = (25, 25, 25)
        av.put(canvas, f"{video.stem}   frame {t}/{T - 1} ({t / fps:.1f} s)   policy attention (diffusion policy) vs reward-model attention (ResNet18, vision only)", (8, 20), 0.5)
        head = frames[t][:, :640]
        left, right = cams["rgb_left_wrist"][t].copy(), cams["rgb_right_wrist"][t].copy()
        for im, cam in ((left, "rgb_left_wrist"), (right, "rgb_right_wrist")):
            x0, y0, x1, y1 = rois[cam]; cv2.rectangle(im, (x0, y0), (x1, y1), (255, 255, 0), 2)
            cv2.putText(im, "crop (policy = reward)", (x0 + 2, max(y0 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        for c, (im, title) in enumerate([(head, "raw head"), (left, "raw left wrist"), (right, "raw right wrist")]):
            canvas[HDR:HDR + CH + TB, c * CW:(c + 1) * CW] = av.cell(im, title)
        pl = bg.copy(); xc = px(t); cv2.line(pl, (xc, TB + 22), (xc, CH + TB - 20), (255, 255, 255), 1)
        for i, h in enumerate("AB"):
            av.put(pl, f"hole {h} ({'left' if h == 'A' else 'right'}) {P[h][t]:.2f}", (4 + 120 * i, CH + TB - 22 + 12), 0.33, PCOL[h])
        canvas[HDR:HDR + CH + TB, 3 * CW:] = pl
        cols = [(f"policy: {names[cam]}", pol_crops[cam][t], pol_att[cam][t]) for cam in policy.cams] + \
               [(f"reward model hole {h}: {names[REWARD_VIEW[h]]}, P={P[h][t]:.2f}", rw_crops[h][t], rw_att[h][t]) for h in "AB"]
        for c, (title, crop, att) in enumerate(cols):
            ratio = float(att.max() * att.size)
            canvas[HDR + (CH + TB):HDR + 2 * (CH + TB), c * CW:(c + 1) * CW] = av.cell(crop, title.split(",")[0] + " (crop)")
            canvas[HDR + 2 * (CH + TB):HDR + 3 * (CH + TB), c * CW:(c + 1) * CW] = av.cell(
                av.overlay(crop, att.reshape(-1), *att.shape), f"attention: peak {att.max():.3f} = {ratio:.0f}x uniform" + (f", P={P[title.split()[3][0]][t]:.2f}" if title.startswith("reward") else ""))
        writer.write(canvas[:, :, ::-1])
        if t in (T // 4, T // 2, 3 * T // 4):
            mid[t] = canvas.copy()
    writer.release()
    cv2.imwrite(str(out_dir / f"{video.stem}_attention.png"), np.concatenate([mid[k] for k in sorted(mid)], 0)[:, :, ::-1])
    ratios = {k: round(float(np.mean([a.max() * a.size for a in v])), 1) for k, v in {**{f"policy_{c}": pol_att[c] for c in policy.cams}, **{f"reward_{h}": rw_att[h] for h in "AB"}}.items()}
    print(f"{video.name}: {T} frames; mean peak/uniform {ratios}; final P(hole) A {P['A'][-1]:.2f} B {P['B'][-1]:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="diffusion run checkpoint (best.pt / last.pt)")
    ap.add_argument("--videos", nargs="+", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    args = ap.parse_args()
    policy = VisuomotorPolicy(args.ckpt, av.dev)
    if policy.is_reg:
        raise SystemExit("give a diffusion checkpoint")
    import torchvision
    resnet = torchvision.models.resnet18(); resnet.load_state_dict(torch.load(av.RESNET_WEIGHTS)); resnet = resnet.to(av.dev).eval()
    heads = reward_heads()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for v in args.videos:
        process(policy, heads, resnet, v, args.out_dir)


if __name__ == "__main__":
    main()
