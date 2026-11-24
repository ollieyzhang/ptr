#!/usr/bin/env python3
"""Can Qwen3-VL-4B and SigLIP2 localize the painted holes INSIDE the split-vision crops? (no color rules, no training)
Crops = the current models' ROIs: hole A (blue) left wrist 272,134,464,326; hole B (red) head 512,320,1280,1024 (+ right wrist 420,220,640,512 on the middle object).
Qwen3-VL: asked for the bounding box of the <color> painted hole in the crop (crop upsampled for small ROIs); its coordinate convention is not assumed, so the box is
  drawn both as relative 0-1000 (green) and as absolute pixels of the image it saw (orange, dashed).
SigLIP2 base: sliding windows (40% of the crop, stride 10%) scored with softmax over ["a <color> painted hole", 3 contrast prompts]; heat map = mean over windows
  covering each pixel, peak marked with a white cross.
Episode 001 of each evaluation set; frames: 10 before, 5 and 40 after the label of that hole turns 1. There are NO ground-truth boxes: the figures are checked by eye.
Writes ./images/localize_<object>.png and ./results/localize_qwen_raw.txt. Usage (repo root, car_assembly env): python <this file>
"""
import re
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
ROI = {"rgb": (512, 320, 1280, 1024), "rgb_left_wrist": (272, 134, 464, 326), "rgb_right_wrist": (420, 220, 640, 512)}
UP = {"rgb": 1.0, "rgb_left_wrist": 3.0, "rgb_right_wrist": 2.0}
CASES = {"middle": (REPO / "data/place_middle_cam/episodes/evaluation_teleop2", [("A", "rgb_left_wrist", "blue", 144), ("B", "rgb", "red", 190), ("B", "rgb_right_wrist", "red", 190)]),
         "large": (REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", [("A", "rgb_left_wrist", "blue", 94), ("B", "rgb", "red", 58)])}
QWEN, SIG = "Qwen/Qwen3-VL-4B-Instruct", "google/siglip2-base-patch16-224"
PROMPT = ("Locate the {c} painted hole (the {c} painted area around the hole on the metal part) in this image. "
          'Output its bounding box in JSON format like [{{"bbox_2d": [x1, y1, x2, y2], "label": "{c} painted hole"}}].')
BOX = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]')


def feats(o):
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def main():
    qp = AutoProcessor.from_pretrained(QWEN)
    qm = AutoModelForImageTextToText.from_pretrained(QWEN, dtype=torch.bfloat16).to("cuda").eval()
    sp = AutoProcessor.from_pretrained(SIG, local_files_only=True)
    sm = AutoModel.from_pretrained(SIG, local_files_only=True, dtype=torch.float16).to("cuda").eval()
    scale, bias = sm.logit_scale.exp().float(), sm.logit_bias.float()
    raw = []

    def text_emb(ts):
        t = sp(text=ts, padding="max_length", max_length=64, return_tensors="pt").to("cuda")
        e = feats(sm.get_text_features(input_ids=t["input_ids"])).float()
        return e / e.norm(dim=-1, keepdim=True)

    def heat(crop, color):
        h, w = crop.shape[:2]
        wh, ww = int(.4 * h), int(.4 * w)
        ys, xs = np.arange(0, h - wh + 1, max(int(.1 * h), 1)), np.arange(0, w - ww + 1, max(int(.1 * w), 1))
        wins = [(y, x) for y in ys for x in xs]
        px = sp(images=[cv2.resize(crop[y:y + wh, x:x + ww], (224, 224), interpolation=cv2.INTER_AREA) for y, x in wins], return_tensors="pt")["pixel_values"].to("cuda").half()
        e = feats(sm.get_image_features(pixel_values=px)).float(); e = e / e.norm(dim=-1, keepdim=True)
        te = text_emb([f"a {color} painted hole", "a plain metal part", "a table with many small holes", "a robot gripper"])
        pr = torch.softmax(scale * (e @ te.T) + bias, dim=-1)[:, 0].cpu().numpy()
        acc, cnt = np.zeros((h, w)), np.zeros((h, w))
        for (y, x), p in zip(wins, pr):
            acc[y:y + wh, x:x + ww] += p; cnt[y:y + wh, x:x + ww] += 1
        return acc / np.maximum(cnt, 1)

    for obj, (root, views) in CASES.items():
        z = np.load(root / "raw" / "episode_001.npz", allow_pickle=True)
        fig, ax = plt.subplots(len(views), 6, figsize=(21, 3.9 * len(views)))
        for r, (hole, cam, color, t0) in enumerate(views):
            x0, y0, x1, y1 = ROI[cam]
            for c, off in enumerate((-10, 5, 40)):
                t = min(max(t0 + off, 0), len(z[cam]) - 1)
                crop = z[cam][t][y0:y1, x0:x1]
                up = cv2.resize(crop, None, fx=UP[cam], fy=UP[cam], interpolation=cv2.INTER_CUBIC) if UP[cam] != 1 else crop
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(c=color)}]}]
                text = qp.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = qp(text=[text], images=[Image.fromarray(up)], return_tensors="pt").to("cuda")
                out = qm.generate(**inp, max_new_tokens=80, do_sample=False)
                ans = qp.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                raw.append(f"{obj} hole {hole} {cam} f{t}: {ans!r}")
                a = ax[r, 2 * c]; a.imshow(crop); a.axis("off"); a.set_title(f"Qwen box: {obj} {hole} ({color}) {cam} f{t}", fontsize=8)
                h, w = crop.shape[:2]
                m = BOX.search(ans)
                if m:
                    bx1, by1, bx2, by2 = map(float, m.groups())
                    a.add_patch(mp.Rectangle((bx1 / 1000 * w, by1 / 1000 * h), (bx2 - bx1) / 1000 * w, (by2 - by1) / 1000 * h, fill=False, ec="lime", lw=2))
                    s = 1 / UP[cam]
                    a.add_patch(mp.Rectangle((bx1 * s, by1 * s), (bx2 - bx1) * s, (by2 - by1) * s, fill=False, ec="orange", lw=2, ls="--"))
                hm = heat(crop, color)
                a = ax[r, 2 * c + 1]; a.imshow(crop); a.imshow(hm, cmap="jet", alpha=.45); a.axis("off")
                py, px_ = np.unravel_index(np.argmax(hm), hm.shape)
                a.plot([px_], [py], "w+", ms=14, mew=2); a.set_title(f"SigLIP2 heat (peak +), max {hm.max():.2f}", fontsize=8)
        fig.tight_layout(); fig.savefig(HERE / "images" / f"localize_{obj}.png", dpi=50); plt.close(fig)
        print("wrote", obj, flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "localize_qwen_raw.txt").write_text("\n".join(raw) + "\n")


if __name__ == "__main__":
    main()
