#!/usr/bin/env python3
"""Two pictures for hole B of the new demo: the training crop box vs the shifted box (scale 0.85, 40 px left, 40 px down), one frame BEFORE insertion
(F/T-only B reward low) and one frame DURING insertion (F/T-only B reward at its peak). Shows the full right-wrist frame with both boxes, and both crops with
the vision P(B) at that frame. No training. Writes results/new_demo_check/box_shift_B_{not_inserted,inserted}.png."""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import FT_RUN, NEW, VISION_RUN, ft_scores  # noqa: E402
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor, crop_resize  # noqa: E402

TRAIN_BOX, SHIFT_BOX = (420, 220, 640, 512), (396, 264, 583, 512)      # SHIFT_BOX: best box of box_sweep_check.py for hole B
pred = AttnFtResnetPredictor(VISION_RUN, device="cuda" if torch.cuda.is_available() else "cpu")
z = np.load(NEW, allow_pickle=True); fr = z["rgb_right_wrist"]
ft = ft_scores(FtHoleGruPredictor(FT_RUN), Path(NEW))[:, 1]
ep = load_twist_wrench_episode(Path(NEW), wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
x_ft = torch.from_numpy(pred.scaler.transform(ep["features"]).astype(np.float32)).to(pred.device)
spec = pred.holes["B"]


@torch.no_grad()
def p_b(box):
    c = [crop_resize(f, box, spec["input_hw"]) for f in fr]
    tok = torch.cat([pred._tokens(c[i:i + 64]) for i in range(0, len(c), 64)])
    return torch.sigmoid(pred.models["B"](x_ft, tok)[0]).cpu().numpy()


P = {"training box": p_b(TRAIN_BOX), "shifted box": p_b(SHIFT_BOX)}
frames = {"not_inserted": int(len(fr) * 0.55), "inserted": int(np.argmax(ft))}


def txt(img, s, org, col):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)


out = HERE / "results/new_demo_check"
for name, t in frames.items():
    full = cv2.cvtColor(np.ascontiguousarray(fr[t]), cv2.COLOR_RGB2BGR)
    for box, col in ((TRAIN_BOX, (0, 200, 255)), (SHIFT_BOX, (0, 220, 0))):
        cv2.rectangle(full, box[:2], box[2:], col, 3)
    txt(full, f"orange: training box {TRAIN_BOX}", (8, 26), (0, 200, 255)); txt(full, f"green: shifted box {SHIFT_BOX}", (8, 52), (0, 220, 0))
    tiles = []
    for (k, box), col in zip((("training box", TRAIN_BOX), ("shifted box", SHIFT_BOX)), ((0, 200, 255), (0, 220, 0))):
        c = cv2.cvtColor(crop_resize(fr[t], box, spec["input_hw"]), cv2.COLOR_RGB2BGR); c = cv2.resize(c, None, fx=1.5, fy=1.5)
        txt(c, f"{k}: vision P(B)={P[k][t]:.2f}", (6, 24), col); tiles.append(c)
    bot = np.full((tiles[0].shape[0], 1280, 3), 30, np.uint8)
    bot[:, :tiles[0].shape[1]] = tiles[0]; bot[:, 640:640 + tiles[1].shape[1]] = tiles[1]
    title = np.full((40, 1280, 3), 30, np.uint8)
    txt(title, f"hole B, frame {t}/{len(fr) - 1}: {'NOT inserted yet' if name == 'not_inserted' else 'INSERTED'}   F/T-only P(B)={ft[t]:.2f}", (8, 28), (255, 255, 255))
    canvas = np.vstack([title, np.hstack([full, np.full((512, 640, 3), 30, np.uint8)]), bot])
    cv2.imwrite(str(out / f"box_shift_B_{name}.png"), canvas); print(name, t, {k: round(float(v[t]), 2) for k, v in P.items()}, "F/T", round(float(ft[t]), 2))
