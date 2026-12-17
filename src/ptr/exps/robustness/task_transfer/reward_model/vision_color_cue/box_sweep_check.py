#!/usr/bin/env python3
"""Does the vision reward of the NEW demo come back if the crop box is moved / scaled? (camera-position check; no training)
For hole A and hole B, shift the box by dx, dy (pixels) and scale it, re-score the new clip with the vision model, report max P and the 5-step held P.
Writes results/new_demo_check/box_sweep.md. Usage (repo root): PYTHONPATH=. .venv/bin/python <this file>"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import NEW, VISION_RUN  # noqa: E402
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor, crop_resize  # noqa: E402

pred = AttnFtResnetPredictor(VISION_RUN, device="cuda" if torch.cuda.is_available() else "cpu")
z = np.load(NEW, allow_pickle=True)
ep = load_twist_wrench_episode(Path(NEW), wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
x_ft = torch.from_numpy(pred.scaler.transform(ep["features"]).astype(np.float32)).to(pred.device)
W, H = 640, 512


@torch.no_grad()
def score(h, roi):
    spec = pred.holes[h]; fr = z[spec["camera"]]
    c = [crop_resize(f, roi, spec["input_hw"]) for f in fr]
    tok = torch.cat([pred._tokens(c[i:i + 64]) for i in range(0, len(c), 64)])
    return torch.sigmoid(pred.models[h](x_ft, tok)[0 if h == "A" else 0]).cpu().numpy() if False else torch.sigmoid(pred.models[h](x_ft, tok)[0]).cpu().numpy()


def box(roi, dx, dy, s):
    x0, y0, x1, y1 = roi; cx, cy = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy; w, h = (x1 - x0) * s, (y1 - y0) * s
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2)); x1, y1 = int(round(x0 + w)), int(round(y0 + h))
    sx, sy = max(0, -x0), max(0, -y0); ex, ey = max(0, x1 - W), max(0, y1 - H)         # keep inside the image
    return x0 + sx - ex, y0 + sy - ey, x1 + sx - ex, y1 + sy - ey


md = ["# Crop-box sweep on the new demo (vision model)\n", "max P / held-5 P (best 5-step minimum) per box. Training box = dx 0, dy 0, scale 1.0.\n"]
best = {}
for h in ("A", "B"):
    base = tuple(pred.holes[h]["roi"]); md += [f"\n## Hole {h} (box {base})\n", "| scale | dx \\ dy | " + " | ".join(f"dy {d}" for d in (-40, -20, 0, 20, 40)) + " |", "|---|---|---|---|---|---|---|"]
    best[h] = (0, None)
    for s in (0.85, 1.0, 1.2):
        for dx in (-40, -20, 0, 20, 40):
            row = []
            for dy in (-40, -20, 0, 20, 40):
                p = score(h, box(base, dx, dy, s)); held = max(p[i:i + 5].min() for i in range(len(p) - 4))
                row.append(f"{p.max():.2f}/{held:.2f}")
                if held > best[h][0]: best[h] = (held, (s, dx, dy, box(base, dx, dy, s)))
            md.append(f"| {s} | dx {dx} | " + " | ".join(row) + " |")
    md.append(f"\nBest held-5 P for hole {h}: {best[h][0]:.2f} at (scale, dx, dy, box) = {best[h][1]}\n")
out = HERE / "results/new_demo_check/box_sweep.md"; out.write_text("\n".join(md) + "\n"); print("\n".join(md))
