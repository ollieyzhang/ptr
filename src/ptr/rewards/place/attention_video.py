#!/usr/bin/env python3
"""Attention-map video of one episode for the Vision + F/T reward model with the frozen vision-only attention
(data/vision_color_cue/fused_frozen_attn/<encoder>/<object>/, encoders SigLIP2 and ResNet18 side by side). Self-contained apart from vision_ft_attn_gru.py.

Layout of the mp4 (1280 x 864):
  row 1  raw perception: left wrist | head | right wrist (crop boxes drawn: yellow = SigLIP2 crops, cyan = a different ResNet18 crop) | probability traces over time
         (P of hole A / B for both encoders, the 0.85 threshold, the labels, a cursor at the current frame)
  row 2  the cropped images the models see over time: SigLIP2 hole A | SigLIP2 hole B | ResNet18 hole A | ResNet18 hole B
  row 3  the attention maps (mean of the 2 queries, normalized per frame; peak value and P(hole) in the title) over those crops

Usage (repo root, car_assembly env):
  python src/ptr/rewards/place/attention_video.py --object large --root <folder with raw/> --episode episode_003 --out out.mp4 [--cond "no markers"] [--fps 5]
  python src/ptr/rewards/place/attention_video.py --batch     # no-marker demos (large 003, 004; middle 000, 001) + evaluation episode 001 of each object -> images/attention_maps/videos/
The episode folder needs raw/<episode>.npz (camera frames, wrench, poses) and raw/holes_<episode>.npz (hole labels).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.ptr.rewards.place.classifier_common import FeatureScaler, causal_highpass_wrench, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel, siglip_preprocess  # noqa: E402

V = _REPO / "data/vision_color_cue"
SIGLIP_ID = "google/siglip2-base-patch16-224"
RESNET_WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
CM = _REPO / "src/ptr/exps/robustness/color_markers/reward_model"
EVAL_ROOT = {"large": _REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "middle": _REPO / "data/place_middle_cam/episodes/evaluation_teleop2"}
dev = "cuda"

ENCODERS = ("siglip2", "resnet18")
D_IN = {"siglip2": 768, "resnet18": 256}
FULL_A, B_MID, B_LARGE = [272, 134, 464, 326], [420, 220, 640, 512], [1060, 657, 1260, 790]
# (encoder, object, hole) -> camera, crop box, encoder input (SigLIP2: square size; ResNet18: (H, W))
VIEW = {("siglip2", "large", "A"): ("rgb_left_wrist", FULL_A, 224), ("siglip2", "large", "B"): ("rgb", B_LARGE, 448),
        ("siglip2", "middle", "A"): ("rgb_left_wrist", FULL_A, 224), ("siglip2", "middle", "B"): ("rgb_right_wrist", B_MID, 224),
        ("resnet18", "large", "A"): ("rgb_left_wrist", [301, 177, 421, 297], (224, 224)), ("resnet18", "large", "B"): ("rgb", B_LARGE, (224, 336)),
        ("resnet18", "middle", "A"): ("rgb_left_wrist", FULL_A, (224, 224)), ("resnet18", "middle", "B"): ("rgb_right_wrist", B_MID, (288, 224))}
# token grids (rows, cols) of the attention maps
GRID = {"siglip2": {("middle", "A"): (14, 14), ("middle", "B"): (14, 14), ("large", "A"): (14, 14), ("large", "B"): (28, 28)},
        "resnet18": {("middle", "A"): (14, 14), ("middle", "B"): (18, 14), ("large", "A"): (14, 14), ("large", "B"): (14, 21)}}
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)

CW, CH, TB, HDR = 320, 256, 22, 30        # panel width / height, title bar, header
COLORS = {("siglip2", "A"): (60, 120, 255), ("siglip2", "B"): (255, 80, 80), ("resnet18", "A"): (0, 200, 200), ("resnet18", "B"): (255, 170, 0)}   # RGB
SHORT = {"siglip2": "sig", "resnet18": "res"}


# ---- features and tokens ---------------------------------------------------------------------------------------------------------
def ft_features(raw: Path) -> np.ndarray:
    """(T, 246) twist + high-passed 40 x 6 wrench window per frame, as the models were trained."""
    ep = load_twist_wrench_episode(raw, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    return ep["features"].astype(np.float32)


@torch.no_grad()
def siglip_tokens(model, crops, size: int, bs: int = 24) -> np.ndarray:
    out = []
    for i in range(0, len(crops), bs):
        px = torch.cat([siglip_preprocess(c, size) for c in crops[i:i + bs]]).to(dev).half()
        out.append(model.vision_model(pixel_values=px, interpolate_pos_encoding=size != 224).last_hidden_state.cpu())
    return torch.cat(out).numpy()


def resnet_crop(frame: np.ndarray, roi, hw) -> np.ndarray:
    x0, y0, x1, y1 = roi; H, W = hw
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC if max(H, W) > max(crop.shape[:2]) else cv2.INTER_AREA)


@torch.no_grad()
def resnet_tokens(model, imgs, bs: int = 64) -> np.ndarray:
    """Frozen ImageNet ResNet18 layer3 tokens (N, h*w, 256)."""
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(((np.stack(imgs[i:i + bs]).astype(np.float32) / 255. - MEAN) / STD)).permute(0, 3, 1, 2).to(dev)
        x = model.layer3(model.layer2(model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))))
        out.append(x.flatten(2).transpose(1, 2).half().cpu())
    return torch.cat(out).numpy()


class Models:
    """The two frozen encoders and the per-(encoder, object, hole) models, loaded once."""

    def __init__(self):
        import torchvision
        from transformers import AutoModel
        self.siglip = AutoModel.from_pretrained(SIGLIP_ID, local_files_only=True, dtype=torch.float16).to(dev).eval()
        self.resnet = torchvision.models.resnet18(); self.resnet.load_state_dict(torch.load(RESNET_WEIGHTS)); self.resnet = self.resnet.to(dev).eval()
        self._m: dict = {}

    def head(self, enc: str, obj: str, hole: str) -> VisionFtModel:
        k = (enc, obj, hole)
        if k not in self._m:
            m = VisionFtModel(d_in=D_IN[enc], use_ft=True).to(dev).eval()
            m.load_state_dict(torch.load(V / "fused_frozen_attn" / enc / obj / f"hole{hole}.pt")); self._m[k] = m
        return self._m[k]


def analyse(models: Models, obj: str, raw: Path):
    """-> the episode arrays and {(encoder, hole): dict(P (T,), att (T, N), cam, roi, grid)}."""
    z = np.load(raw, allow_pickle=True); out = {}
    ft_raw = ft_features(raw)
    for enc in ENCODERS:
        x_ft = torch.from_numpy(FeatureScaler.load(V / "fused_frozen_attn" / enc / obj / "scaler.pkl").transform(ft_raw).astype(np.float32)).to(dev)
        for hole in "AB":
            cam, roi, inp = VIEW[(enc, obj, hole)]; x0, y0, x1, y1 = roi; frames = z[cam]
            tok = (siglip_tokens(models.siglip, [f[y0:y1, x0:x1] for f in frames], inp) if enc == "siglip2"
                   else resnet_tokens(models.resnet, [resnet_crop(f, roi, inp) for f in frames]))
            with torch.no_grad():
                lg, att = models.head(enc, obj, hole)(x_ft, torch.from_numpy(tok).to(dev).float())
            out[(enc, hole)] = dict(P=torch.sigmoid(lg).cpu().numpy(), att=att.mean(1).cpu().numpy(), cam=cam, roi=roi, grid=GRID[enc][(obj, hole)])
    return z, out


# ---- drawing ---------------------------------------------------------------------------------------------------------------------
def put(img, text, org, scale=0.45, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def fit(img, w=CW, h=CH):
    s = min(w / img.shape[1], h / img.shape[0]); r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8); y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2; out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def cell(img, title):
    out = np.zeros((CH + TB, CW, 3), np.uint8); out[:TB] = (35, 35, 35); put(out, title, (4, 15), 0.4); out[TB:] = fit(img)
    return out


def overlay(crop, att, gh, gw):
    m = cv2.resize(att.reshape(gh, gw), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC); m = np.clip(m / max(m.max(), 1e-9), 0, 1)
    heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.5 * crop + 0.5 * heat).astype(np.uint8)


def plot_background(T, res, lab):
    bg = np.full((CH + TB, CW, 3), 20, np.uint8); bg[:TB] = (35, 35, 35); put(bg, "reward model P(hole) over time", (4, 15), 0.4)
    x0, x1, y0, y1 = 32, CW - 8, TB + 22, CH + TB - 34
    px = lambda t: int(x0 + (x1 - x0) * t / max(T - 1, 1)); py = lambda p: int(y1 - (y1 - y0) * p)   # noqa: E731
    for p in (0, 0.5, 1.0):
        cv2.line(bg, (x0, py(p)), (x1, py(p)), (70, 70, 70), 1); put(bg, f"{p:g}", (4, py(p) + 4), 0.35)
    cv2.line(bg, (x0, py(0.85)), (x1, py(0.85)), (120, 120, 120), 1, cv2.LINE_AA); put(bg, "0.85", (x1 - 30, py(0.85) - 3), 0.33, (180, 180, 180))
    for j, h in enumerate("AB"):                                    # label bars under the axis: hole filled = green (A) / orange (B)
        put(bg, h, (14, y1 + 12 + 7 * j), 0.33)
        for t in range(T):
            if lab[t, j]:
                cv2.line(bg, (px(t), y1 + 6 + 7 * j), (px(t), y1 + 11 + 7 * j), (0, 200, 0) if h == "A" else (255, 140, 0), 1)
    for (enc, h), r in res.items():
        cv2.polylines(bg, [np.array([[px(t), py(r["P"][t])] for t in range(T)], np.int32)], False, COLORS[(enc, h)], 1, cv2.LINE_AA)
    for i, ((enc, h), c) in enumerate(COLORS.items()):
        put(bg, f"{SHORT[enc]} {h}", (x0 + 6 + 62 * i, TB + 10), 0.33, c)
    return bg


def render(models: Models, obj: str, root: Path, ep: str, out_path: Path, fps: float, cond: str) -> None:
    raw = root / "raw" / f"{ep}.npz"
    z, res = analyse(models, obj, raw)
    lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1; T = len(lab)
    bg = plot_background(T, res, lab)
    names = {"rgb_left_wrist": "left wrist", "rgb": "head", "rgb_right_wrist": "right wrist"}
    W, Ht = 4 * CW, HDR + 3 * (CH + TB)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, Ht))
    cams = {c: z[c] for c in names}
    for t in range(T):
        canvas = np.zeros((Ht, W, 3), np.uint8); canvas[:HDR] = (25, 25, 25)
        put(canvas, f"{obj} object, {cond}, {ep}   frame {t}/{T - 1} ({t / 5:.1f} s)", (8, 20), 0.55)
        for j, h in enumerate("AB"):
            put(canvas, f"hole {h}: {'FILLED' if lab[t, j] else 'not filled'}", (W - 330 + 150 * j, 20), 0.5, (0, 255, 0) if lab[t, j] else (200, 200, 200))
        for c, cam in enumerate(names):                                                    # row 1: raw cameras with the crop boxes
            im = cams[cam][t].copy(); big = im.shape[1] > 700
            for (enc, h), r in res.items():
                if r["cam"] != cam or (enc == "resnet18" and res[("siglip2", h)]["roi"] == r["roi"]):
                    continue                                                               # same box as SigLIP2: draw it once
                x0, y0, x1, y1 = [int(v) for v in r["roi"]]; col = (255, 255, 0) if enc == "siglip2" else (0, 255, 255)
                cv2.rectangle(im, (x0, y0), (x1, y1), col, 4 if big else 2)
                cv2.putText(im, f"{SHORT[enc]} {h}", (x0 + 3, max(y0 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 1.2 if big else 0.6, col, 2, cv2.LINE_AA)
            canvas[HDR:HDR + CH + TB, c * CW:(c + 1) * CW] = cell(im, f"raw {names[cam]}")
        pl = bg.copy(); xc = int(32 + (CW - 8 - 32) * t / max(T - 1, 1)); cv2.line(pl, (xc, TB + 22), (xc, CH + TB - 34), (255, 255, 255), 1)
        for i, ((enc, h), r) in enumerate(res.items()):
            put(pl, f"{SHORT[enc]} {h} {r['P'][t]:.2f}", (4 + 78 * i, CH + TB - 4), 0.32, COLORS[(enc, h)])
        canvas[HDR:HDR + CH + TB, 3 * CW:] = pl
        for c, (enc, h) in enumerate([("siglip2", "A"), ("siglip2", "B"), ("resnet18", "A"), ("resnet18", "B")]):    # rows 2 and 3
            r = res[(enc, h)]; x0, y0, x1, y1 = r["roi"]; crop = cams[r["cam"]][t][y0:y1, x0:x1]; gh, gw = r["grid"]
            canvas[HDR + (CH + TB):HDR + 2 * (CH + TB), c * CW:(c + 1) * CW] = cell(crop, f"{enc} crop, hole {h} ({names[r['cam']]})")
            canvas[HDR + 2 * (CH + TB):HDR + 3 * (CH + TB), c * CW:(c + 1) * CW] = cell(
                overlay(crop, r["att"][t], gh, gw), f"{enc} attention hole {h}: peak {r['att'][t].max():.2f}, P = {r['P'][t]:.2f}")
        vw.write(canvas[:, :, ::-1])
    vw.release(); print("wrote", out_path, f"({T} frames)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", choices=["large", "middle"]); ap.add_argument("--root", type=Path); ap.add_argument("--episode"); ap.add_argument("--out", type=Path)
    ap.add_argument("--cond", default="episode"); ap.add_argument("--fps", type=float, default=5.0); ap.add_argument("--batch", action="store_true")
    a = ap.parse_args()
    models = Models()
    if a.batch:
        out = _REPO / "images/attention_maps/videos"
        jobs = [("large", CM / "place_large_cam/demos", "episode_003", "no markers"), ("large", CM / "place_large_cam/demos", "episode_004", "no markers"),
                ("middle", CM / "place_middle_cam/demos", "episode_000", "no markers"), ("middle", CM / "place_middle_cam/demos", "episode_001", "no markers"),
                ("large", EVAL_ROOT["large"], "episode_001", "evaluation (markers)"), ("middle", EVAL_ROOT["middle"], "episode_001", "evaluation (markers)")]
        for obj, root, ep, cond in jobs:
            render(models, obj, root, ep, out / f"{obj}_{'nomarker' if 'no' in cond else 'eval'}_{ep}.mp4", a.fps, cond)
    else:
        if not (a.object and a.root and a.episode and a.out):
            ap.error("give --object, --root, --episode and --out (or --batch)")
        render(models, a.object, a.root, a.episode, a.out, a.fps, a.cond)


if __name__ == "__main__":
    main()
