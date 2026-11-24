#!/usr/bin/env python3
"""Attention-map video of the JAX attention pooler (jax_attention_pool.py) on a recorded episode, to check the port by eye.

Per step and per hole (crop box and camera from the reward run's config.json): frozen ResNet18 layer3 tokens (torch) -> JAX AttentionPool with the reward's own frozen weights
(holeA.pt / holeB.pt of data/vision_color_cue/fused_frozen_attn/resnet18/<object>/). The torch Pool of the same weights runs on the same tokens as a cross-check; the title shows the
largest attention difference so far (JAX vs torch).
Layout: row 1 = camera frame with the hole crop box (hole A camera | hole B camera); row 2 = for each hole: crop | JAX attention query 1 | query 2 (overlay, normalized per frame).
Usage (repo root, car_assembly or .venv): python src/ptr/rewards/place/jax_attention_video.py --root <folder with raw/> --episode episode_000:middle ... --out-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.ptr.rewards.place.jax_attention_pool import load_pool  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_gru import Pool  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import HOLES, MEAN, RESNET_WEIGHTS, STD, crop_resize  # noqa: E402

RUN = _REPO / "data/vision_color_cue/fused_frozen_attn/resnet18/{obj}"
RATE_HZ = 5.0
CW, CH = 320, 256


def put(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fit(img, w=CW, h=CH):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


def overlay(crop, att, gh, gw):
    heat = cv2.resize((att / max(att.max(), 1e-9)).reshape(gh, gw).astype(np.float32), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (0.45 * crop + 0.55 * color).astype(np.uint8)


class Attender:
    def __init__(self, obj: str, device: str):
        import torchvision
        self.dev = torch.device(device)
        run = Path(str(RUN).format(obj=obj))
        cfg = json.loads((run / "config.json").read_text())
        self.spec = {h: cfg["holes"][h] for h in HOLES}
        r = torchvision.models.resnet18()
        r.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu"))
        self.resnet = r.to(self.dev).eval()
        self.jax_pool, self.torch_pool = {}, {}
        for h in HOLES:
            mod, params, sd = load_pool(run / self.spec[h]["weights"])
            ref = Pool(d_in=int(sd["pool.norm.weight"].shape[0]), d=mod.d, K=mod.K)
            ref.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("pool.")})
            self.jax_pool[h] = (mod, params)
            self.torch_pool[h] = ref.to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, frames: dict):
        res = {}
        for h in HOLES:
            s = self.spec[h]
            crop = crop_resize(frames[s["camera"]], s["roi"], s["input_hw"])
            x = torch.from_numpy((crop.astype(np.float32) / 255. - MEAN) / STD)[None].permute(0, 3, 1, 2).to(self.dev)
            r = self.resnet
            tok = r.layer3(r.layer2(r.layer1(r.maxpool(r.relu(r.bn1(r.conv1(x))))))).flatten(2).transpose(1, 2)    # (1, N, 256)
            _, ta = self.torch_pool[h](tok)
            mod, params = self.jax_pool[h]
            with jax.default_matmul_precision("highest"):
                _, ja = mod.apply(params, jnp.asarray(tok.cpu().numpy()))
            res[h] = (crop, np.asarray(ja)[0], ta[0].cpu().numpy())                                                  # attention (K, N)
        return res


def render(obj: str, raw: Path, out: Path, device: str) -> None:
    att = Attender(obj, device)
    z = np.load(raw, allow_pickle=True)
    cams = {att.spec[h]["camera"]: z[att.spec[h]["camera"]] for h in HOLES}
    T = len(next(iter(cams.values())))
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, worst = None, 0.0
    for t in range(T):
        res = att({c: v[t] for c, v in cams.items()})
        top, bot = [], []
        for h in HOLES:
            s = att.spec[h]
            full = cams[s["camera"]][t].copy()
            x0, y0, x1, y1 = s["roi"]
            cv2.rectangle(full, (x0, y0), (x1, y1), (255, 255, 0), max(2, full.shape[1] // 300))
            tile = fit(full, 3 * CW, CH)
            put(tile, f"hole {h}: {s['camera']}", (8, 20))
            top.append(tile)
            crop, ja, ta = res[h]
            worst = max(worst, float(np.abs(ja - ta).max()))
            gh, gw = s["token_grid"]
            bot.append(fit(crop, CW, CH))
            for k in range(ja.shape[0]):
                tile = fit(overlay(crop, ja[k], gh, gw), CW, CH)
                put(tile, f"JAX query {k + 1}  peak {ja[k].max():.2f}", (8, 20))
                bot.append(tile)
        frame = np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0)
        frame = np.concatenate([np.zeros((34, frame.shape[1], 3), np.uint8), frame], 0)
        put(frame, f"{obj} {raw.stem}  step {t + 1}/{T}   JAX attention pooler (reward's frozen weights)   max |JAX - torch| so far {worst:.1e}", (8, 22), 0.55)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), RATE_HZ, (frame.shape[1], frame.shape[0]))
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    print(f"saved {out}  ({T} steps, frame {frame.shape[1]}x{frame.shape[0]}, max |JAX - torch| attention {worst:.1e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--episode", nargs="+", required=True, help="episode_NNN:large|middle")
    ap.add_argument("--names", nargs="*", default=[], help="episode_NNN=output_name")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    names = dict(n.split("=") for n in a.names)
    for e in a.episode:
        ep, obj = e.split(":")
        render(obj, a.root / "raw" / f"{ep}.npz", a.out_dir / f"{names.get(ep, ep + '_jax_attention')}.mp4", a.device)


if __name__ == "__main__":
    main()
