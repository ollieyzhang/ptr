#!/usr/bin/env python3
"""SigLIP2 (base, 224) zero-shot on the split-vision crops: does "a metal peg through the <color> hole" vs "an empty <color> hole" follow the hole labels?
No training, no detector. Crops = the current models' ROIs: hole A (blue) left wrist 272,134,464,326; hole B (red) head 512,320,1280,1024
(+ right wrist 420,220,640,512 on the middle object only). Two variants per crop: whole crop resized to 224 ("whole"), and a 3x3 grid of
overlapping tiles with the max score over tiles ("tiles-max", gives the model a chance to see a small patch).
Score = softmax over [positive, negative] SigLIP logits. Reported per object / hole / camera: AUC against raw/holes_<ep>.npz (threshold free),
and accuracy, FP, FN at 0.5. Data: evaluation sets of middle (evaluation_teleop2) and large (evaluation_teleop_training2), episodes 000, 001, all frames.
Writes ./results/siglip2_zeroshot.md and ./images/siglip2_zeroshot_<object>.png. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
SETS = {"middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2", "large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"}
EPS = ["episode_000", "episode_001"]
ROI = {"rgb": (512, 320, 1280, 1024), "rgb_left_wrist": (272, 134, 464, 326), "rgb_right_wrist": (420, 220, 640, 512)}
# (hole column, camera, colour, objects)
VIEWS = [("A", 0, "rgb_left_wrist", "blue", ("middle", "large")), ("B", 1, "rgb", "red", ("middle", "large")),
         ("B", 1, "rgb_right_wrist", "red", ("middle",))]
REPO_ID = "google/siglip2-base-patch16-224"
dev = "cuda"


def feats(out):
    return out if torch.is_tensor(out) else out.pooler_output


def auc(score, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def tiles(img):
    h, w = img.shape[:2]
    th, tw = int(h * 0.5), int(w * 0.5)
    ys, xs = np.linspace(0, h - th, 3).astype(int), np.linspace(0, w - tw, 3).astype(int)
    return [img[y:y + th, x:x + tw] for y in ys for x in xs]


@torch.no_grad()
def main():
    proc = AutoProcessor.from_pretrained(REPO_ID, local_files_only=True)
    model = AutoModel.from_pretrained(REPO_ID, local_files_only=True, dtype=torch.float16).to(dev).eval()
    scale, bias = model.logit_scale.exp().float(), model.logit_bias.float()

    def text_emb(texts):
        t = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(dev)
        e = feats(model.get_text_features(input_ids=t["input_ids"])).float()
        return e / e.norm(dim=-1, keepdim=True)

    def img_emb(crops):
        out = []
        for i in range(0, len(crops), 64):
            px = proc(images=[cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA) for c in crops[i:i + 64]], return_tensors="pt")["pixel_values"].to(dev).half()
            e = feats(model.get_image_features(pixel_values=px)).float()
            out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    rows, plots = [], {}
    for obj, root in SETS.items():
        for ep in EPS:
            z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
            holes = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32) >= 1
            for hole, col, cam, color, objs in VIEWS:
                if obj not in objs:
                    continue
                te = text_emb([f"a metal peg inserted through the {color} painted hole", f"an empty {color} painted hole with nothing inserted"])
                x0, y0, x1, y1 = ROI[cam]
                frames = z[cam]
                whole = img_emb([f[y0:y1, x0:x1] for f in frames])
                tl = img_emb([t for f in frames for t in tiles(f[y0:y1, x0:x1])]).view(len(frames), 9, -1)
                for var, emb in (("whole", whole), ("tiles-max", tl)):
                    lg = scale * (emb @ te.T) + bias            # (..., 2)
                    p = torch.softmax(lg, dim=-1)[..., 0]
                    p = (p.max(dim=1).values if var == "tiles-max" else p).cpu().numpy()
                    rows.append(dict(obj=obj, ep=ep, hole=hole, cam=cam, var=var, p=p, y=holes[:, col]))
                    if ep == EPS[1]:
                        plots[(obj, hole, cam, var)] = (p, holes[:, col])
            print("done", obj, ep, flush=True)
    md = ["SigLIP2 base zero-shot (no training, no detector). Prompt pair: 'a metal peg inserted through the <color> painted hole' vs 'an empty <color> painted hole with nothing inserted'. "
          "AUC = threshold-free ranking of frames with label 1 above label 0 (0.5 = chance); at 0.5: accuracy, FP frames, FN frames. Episodes 000+001 pooled, all frames.", "",
          "| Object | Hole (colour, camera) | Variant | AUC | Acc / FP / FN at 0.5 | Label-1 frames |", "|---|---|---|---|---|---|"]
    keys = sorted({(r["obj"], r["hole"], r["cam"], r["var"]) for r in rows}, key=lambda k: (k[0], k[1], k[2], k[3]))
    for obj, hole, cam, var in keys:
        sel = [r for r in rows if (r["obj"], r["hole"], r["cam"], r["var"]) == (obj, hole, cam, var)]
        p, y = np.concatenate([r["p"] for r in sel]), np.concatenate([r["y"] for r in sel])
        pos = p >= 0.5
        color = "blue" if hole == "A" else "red"
        md.append(f"| {obj} | {hole} ({color}, {cam}) | {var} | {auc(p, y):.2f} | {100 * (pos == y).mean():.1f}% / {int((pos & ~y).sum())} / {int((~pos & y).sum())} | {int(y.sum())} of {len(y)} |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "siglip2_zeroshot.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for obj in SETS:
        ks = [k for k in plots if k[0] == obj]
        fig, ax = plt.subplots(len(ks), 1, figsize=(11, 2.4 * len(ks)), sharex=True)
        for a, k in zip(np.atleast_1d(ax), ks):
            p, y = plots[k]
            a.plot(p, label="P(peg through hole)"); a.plot(y, "k--", alpha=.5, label="label"); a.set_title(f"{k[0]} {EPS[1]} hole {k[1]} {k[2]} {k[3]}", fontsize=8); a.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(HERE / "images" / f"siglip2_zeroshot_{obj}.png", dpi=65); plt.close(fig)


if __name__ == "__main__":
    main()
