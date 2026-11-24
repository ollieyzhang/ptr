#!/usr/bin/env python3
"""Qwen3-VL-4B-Instruct zero-shot (no training, no detector): "Is a metal peg passing through the <color> painted hole?" on the split-vision crops.
Same crops/labels/episodes as siglip2_zeroshot.py (hole A blue: left wrist ROI; hole B red: head ROI, plus right wrist ROI on the middle object).
Score = softmax over the first-token logits of "Yes" vs "No". Every STEP-th frame of episodes 000, 001. Reports AUC (threshold free), accuracy / FP / FN at 0.5,
and the median latency per query (the reward needs a few ms-100 ms; this tells how far a VLM is from that).
Writes ./results/qwen_vl_zeroshot.md and ./images/qwen_vl_zeroshot_<object>.png. Usage (repo root, car_assembly env): python <this file> [--step 2]
"""
import argparse
import time
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
SETS = {"middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2", "large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"}
EPS = ["episode_000", "episode_001"]
ROI = {"rgb": (512, 320, 1280, 1024), "rgb_left_wrist": (272, 134, 464, 326), "rgb_right_wrist": (420, 220, 640, 512)}
UP = {"rgb": 1.0, "rgb_left_wrist": 3.0, "rgb_right_wrist": 2.0}   # upsample small crops so the model sees detail
VIEWS = [("A", 0, "rgb_left_wrist", "blue", ("middle", "large")), ("B", 1, "rgb", "red", ("middle", "large")),
         ("B", 1, "rgb_right_wrist", "red", ("middle",))]
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
Q = ("This image is a close-up of a metal part with a {c} painted hole. Is a metal peg or bolt currently passing through the {c} painted hole "
     "(inserted into it)? Answer with Yes or No only.")


def auc(score, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    tok = proc.tokenizer
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    lat, rows, plots = [], [], {}

    def score(img, color):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q.format(c=color)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
        torch.cuda.synchronize(); t = time.perf_counter()
        lg = model(**inp).logits[0, -1].float()
        torch.cuda.synchronize(); lat.append((time.perf_counter() - t) * 1e3)
        return float(torch.softmax(lg[[yes, no]], 0)[0])

    for obj, root in SETS.items():
        for ep in EPS:
            z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
            holes = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"].astype(np.float32) >= 1
            for hole, col, cam, color, objs in VIEWS:
                if obj not in objs:
                    continue
                x0, y0, x1, y1 = ROI[cam]
                idx = np.arange(0, len(z[cam]), a.step)
                fr = z[cam]
                p = []
                for i in idx:
                    c = fr[i][y0:y1, x0:x1]
                    if UP[cam] != 1.0:
                        c = cv2.resize(c, None, fx=UP[cam], fy=UP[cam], interpolation=cv2.INTER_CUBIC)
                    p.append(score(Image.fromarray(c), color))
                rows.append(dict(obj=obj, ep=ep, hole=hole, cam=cam, p=np.array(p), y=holes[idx, col], idx=idx))
                print("done", obj, ep, hole, cam, f"median latency so far {np.median(lat):.0f} ms", flush=True)
    md = [f"Qwen3-VL-4B-Instruct zero-shot (bf16, RTX 5090; no training, no detector). Question: is a metal peg passing through the <color> painted hole (Yes/No); "
          f"score = P(Yes) vs P(No). Every {a.step}-th frame of episodes 000+001. Median latency per query {np.median(lat):.0f} ms (p95 {np.percentile(lat, 95):.0f} ms). "
          "AUC: 0.5 = chance, 1.0 = perfect.", "", "| Object | Hole (colour, camera) | AUC | Acc / FP / FN at 0.5 | Label-1 frames |", "|---|---|---|---|---|"]
    keys = sorted({(r["obj"], r["hole"], r["cam"]) for r in rows})
    for obj, hole, cam in keys:
        sel = [r for r in rows if (r["obj"], r["hole"], r["cam"]) == (obj, hole, cam)]
        p, y = np.concatenate([r["p"] for r in sel]), np.concatenate([r["y"] for r in sel])
        pos = p >= 0.5
        md.append(f"| {obj} | {hole} ({'blue' if hole == 'A' else 'red'}, {cam}) | {auc(p, y):.2f} | {100 * (pos == y).mean():.1f}% / {int((pos & ~y).sum())} / {int((~pos & y).sum())} | {int(y.sum())} of {len(y)} |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "qwen_vl_zeroshot.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    for obj in SETS:
        rs = [r for r in rows if r["obj"] == obj and r["ep"] == EPS[1]]
        fig, ax = plt.subplots(len(rs), 1, figsize=(11, 2.4 * len(rs)), sharex=True)
        for axx, r in zip(np.atleast_1d(ax), rs):
            axx.plot(r["idx"], r["p"], label="P(Yes)"); axx.plot(r["idx"], r["y"], "k--", alpha=.5, label="label")
            axx.set_title(f"{obj} {r['ep']} hole {r['hole']} {r['cam']}", fontsize=8); axx.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(HERE / "images" / f"qwen_vl_zeroshot_{obj}.png", dpi=65); plt.close(fig)


if __name__ == "__main__":
    main()
