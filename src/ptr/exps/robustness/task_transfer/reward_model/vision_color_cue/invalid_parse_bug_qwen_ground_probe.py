#!/usr/bin/env python3
"""Can Qwen3-VL-4B localize the painted holes? Ask for the bounding box of the <color> painted hole on FULL camera frames (no crop, no color rules).
Hole A (blue): left wrist frame; hole B (red): head frame, plus right wrist frame on the middle object. Episode 001 of each evaluation set, 4 frames each.
Qwen's box coordinate convention is not assumed: the figure draws the box read as relative 0-1000 (green) and as absolute pixels (orange).
Writes ./images/qwen_ground_<object>.png and ./results/qwen_ground_raw.txt (the raw answers). Usage (repo root, car_assembly env): python <this file>
"""
import json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
CASES = {"middle": (REPO / "data/place_middle_cam/episodes/evaluation_teleop2", [("A", "rgb_left_wrist", "blue", 144), ("B", "rgb", "red", 190), ("B", "rgb_right_wrist", "red", 190)]),
         "large": (REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", [("A", "rgb_left_wrist", "blue", 94), ("B", "rgb", "red", 58)])}
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
P = ("Locate the {c} painted hole (the {c} painted area on the metal part around the hole) in this image. "
     'Output its bounding box in JSON format like [{{"bbox_2d": [x1, y1, x2, y2], "label": "{c} painted hole"}}].')


@torch.no_grad()
def main():
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    raw = []
    for obj, (root, views) in CASES.items():
        z = np.load(root / "raw" / "episode_001.npz", allow_pickle=True)
        fig, ax = plt.subplots(len(views), 4, figsize=(18, 4.3 * len(views)))
        for r, (hole, cam, color, t0) in enumerate(views):
            fr = z[cam]
            for c, t in enumerate([20, t0 - 10, t0 + 5, t0 + 40]):
                t = min(max(t, 0), len(fr) - 1)
                img = Image.fromarray(fr[t])
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": P.format(c=color)}]}]
                text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
                out = model.generate(**inp, max_new_tokens=80, do_sample=False)
                ans = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                raw.append(f"{obj} hole {hole} {cam} frame {t}: {ans!r}")
                a = ax[r, c]; a.imshow(fr[t]); a.axis("off")
                W, H = img.size
                m = re.findall(r"-?\d+\.?\d*", ans[ans.find("bbox_2d"):]) if "bbox_2d" in ans else []
                if len(m) >= 4:
                    x1, y1, x2, y2 = map(float, m[:4])
                    a.add_patch(mp.Rectangle((x1 / 1000 * W, y1 / 1000 * H), (x2 - x1) / 1000 * W, (y2 - y1) / 1000 * H, fill=False, ec="lime", lw=2))
                    a.add_patch(mp.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="orange", lw=2, ls="--"))
                a.set_title(f"{obj} hole {hole} ({color}) {cam} f{t}", fontsize=9)
        fig.tight_layout(); fig.savefig(HERE / "images" / f"qwen_ground_{obj}.png", dpi=55); plt.close(fig)
        print("wrote", obj, flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "qwen_ground_raw.txt").write_text("\n".join(raw) + "\n")
    print("\n".join(raw[:6]))


if __name__ == "__main__":
    main()
