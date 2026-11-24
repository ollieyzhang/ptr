#!/usr/bin/env python3
"""
Why does the vision (fusion) success classifier fail on a new setup? Compare ONE new demo with old demos of the same object. No training.

Checks (all on the *_clean_contact.npz clips, middle object):
  1. SCORES    vision reward and F/T-only reward on the new clip and on old reference clips: per-hole P(A), P(B) in the last quarter.
  2. LIGHT     brightness / colour statistics of the two crops the model reads (new vs old).
  3. CAMERA    final TCP pose (chassis frame) of the new clip vs the old clips = how far the jig / hole moved relative to the robot.
  4. ATTRIBUTION  per-channel mean/std colour matching of the crops (a rough 'light change'): old clips made to look like the new light, and the
               new clip made to look like the old light, then re-scored by the vision model. If the new clip recovers with old light, light is the cause.

Assumption: the new demo ends with the part inserted (both holes filled); there is no per-step label for it.
Writes results/new_demo_check/{summary.md, scores.png} next to this script; the data is only read.

Usage (repo root):
    PYTHONPATH=. .venv/bin/python src/ptr/exps/robustness/task_transfer/reward_model/vision_color_cue/new_vs_old_check.py
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6]))

from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import HOLES, AttnFtResnetPredictor, crop_resize  # noqa: E402

VISION_RUN = "data/vision_color_cue/fused_frozen_attn/resnet18/middle"
FT_RUN = "data/pooled_large_middle_ft/runs/ft_hole/stateful_gru_wrench_enc_20261110_114104"
NEW = "data/place_middle_cam/episodes/2026-11-18/dataset/episode_000_seg00_clean_contact.npz"
OLD_DIR = "data/place_middle_cam/episodes/evaluation_teleop2/dataset"      # old setup, NOT used for training the reward model
THR = 0.85


def crops(pred, z, h, transform=None):
    spec = pred.holes[h]
    out = [crop_resize(f, spec["roi"], spec["input_hw"]) for f in z[spec["camera"]]]
    out = np.stack(out)
    return transform(out, h) if transform else out


def light_stats(c):
    """c: (T, H, W, 3) uint8 RGB crops."""
    f = c.reshape(-1, 3)[::7].astype(np.float32)
    hsv = cv2.cvtColor(c.reshape(-1, c.shape[2], 3)[::5], cv2.COLOR_RGB2HSV).reshape(-1, 3)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    red = ((H < 12) | (H > 168)) & (S > 120) & (V > 80)           # rough: red / orange paint
    blue = (H > 100) & (H < 130) & (S > 120) & (V > 50)           # rough: blue paint
    return dict(R=f[:, 0].mean(), G=f[:, 1].mean(), B=f[:, 2].mean(), bright=float(V.mean()), contrast=float(V.std()),
                sat=float(S.mean()), over=float((V > 250).mean()), dark=float((V < 30).mean()), red=float(red.mean()), blue=float(blue.mean()))


@torch.no_grad()
def vision_scores(pred, path, z, transform=None):
    ep = load_twist_wrench_episode(path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    x_ft = torch.from_numpy(pred.scaler.transform(ep["features"]).astype(np.float32)).to(pred.device)
    out = []
    for h in HOLES:
        c = crops(pred, z, h, transform)
        tok = torch.cat([pred._tokens(list(c[i:i + 64])) for i in range(0, len(c), 64)])
        out.append(torch.sigmoid(pred.models[h](x_ft, tok)[0]).cpu().numpy())
    return np.stack(out, 1)


@torch.no_grad()
def ft_scores(ftp, path):
    ep = load_twist_wrench_episode(path, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    x = torch.from_numpy(ftp.scaler.transform(ep["features"]).astype(np.float32)).to(ftp.device)
    return torch.sigmoid(ftp.model(x.unsqueeze(0)).squeeze(0)).cpu().numpy()


def tail(p):
    """Peaks over the clip: max P(A), max P(B), best min(A,B) held for 5 steps (the live success rule without the threshold)."""
    m = p.min(1)
    held = max((m[i:i + 5].min() for i in range(max(len(m) - 4, 1))), default=0.0)
    return p[:, 0].max(), p[:, 1].max(), float(held)


def colour_match(src_stats, dst_stats):
    """Transform that maps per-channel mean/std of src crops onto dst crops (a rough light change)."""
    def f(c, h):
        mu_s, sd_s = src_stats[h]; mu_d, sd_d = dst_stats[h]
        return np.clip((c.astype(np.float32) - mu_s) / sd_s * sd_d + mu_d, 0, 255).astype(np.uint8)
    return f


def chan_stats(c):
    p = c.reshape(-1, 3)[::7].astype(np.float32)
    return p.mean(0), p.std(0) + 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=NEW)
    ap.add_argument("--old_dir", default=OLD_DIR)
    ap.add_argument("--n_old", type=int, default=3)
    ap.add_argument("--train_dir", default="data/place_middle_cam/episodes/training_all_conditions/dataset")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pred = AttnFtResnetPredictor(VISION_RUN, device=dev)
    ftp = FtHoleGruPredictor(FT_RUN)
    ev = [p for p in sorted(Path(args.old_dir).glob("*_clean_contact.npz")) if np.load(p)["success"].mean() > 0.1]
    tr = sorted(Path(args.train_dir).glob("*_clean_contact.npz"))[:args.n_old]
    old_paths = ev + tr
    paths = {"NEW": Path(args.new), **{f"{'eval' if p in ev else 'train'}{i}": p for i, p in enumerate(old_paths)}}
    z = {k: np.load(p, allow_pickle=True) for k, p in paths.items()}
    data = {k: {c: z[k][c] for c in ("rgb_left_wrist", "rgb_right_wrist")} for k in z}
    md = ["# New demo vs old demos (middle object)\n", f"New: `{args.new}`; old: {[p.name for p in old_paths]} from `{args.old_dir}` (old setup, not used in training).\n",
          "Assumption: the new demo ends inserted. P = last quarter of the clip; held-min = share of steps with min(A,B) >= 0.85.\n"]

    # 1. scores
    S_v, S_f = {}, {}
    for k, p in paths.items():
        S_v[k] = vision_scores(pred, p, data[k]); S_f[k] = ft_scores(ftp, p)
    md += ["\n## 1. Scores\n", "| clip | vision max A | vision max B | vision held-min | F/T max A | F/T max B | F/T held-min | vision mean P(A),P(B) on success steps |", "|---|---|---|---|---|---|---|---|"]
    for k in paths:
        a, b, o = tail(S_v[k]); fa, fb, fo = tail(S_f[k])
        su = z[k]["success"].ravel() > 0
        on = f"{S_v[k][su, 0].mean():.2f}, {S_v[k][su, 1].mean():.2f}" if su.any() else "n/a (no label)"
        md.append(f"| {k} | {a:.2f} | {b:.2f} | {o:.2f} | {fa:.2f} | {fb:.2f} | {fo:.2f} | {on} |")

    # 2. light
    md += ["\n## 2. Light / colour of the model's crops (whole clip)\n", "| clip | hole | R | G | B | bright | contrast | sat | over-exposed | dark | red | blue |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    allcrops = {k: {h: crops(pred, data[k], h) for h in HOLES} for k in paths}
    for k in paths:
        for h in HOLES:
            s = light_stats(allcrops[k][h])
            md.append(f"| {k} | {h} | {s['R']:.0f} | {s['G']:.0f} | {s['B']:.0f} | {s['bright']:.0f} | {s['contrast']:.0f} | {s['sat']:.0f} | {s['over']:.1%} | {s['dark']:.1%} | {s['red']:.1%} | {s['blue']:.1%} |")

    # 3. camera / jig position
    md += ["\n## 3. TCP pose in the chassis frame at the lowest point of the clip (x y z [m], rx ry rz [rad]) = deepest insertion\n", "| clip | pose at lowest z | mean base-calibration valid |", "|---|---|---|"]
    fin = {}
    for k in paths:
        fin[k] = z[k]["chassis_T_tcp"][int(np.argmin(z[k]["chassis_T_tcp"][:, 2]))]
        md.append(f"| {k} | {np.array2string(fin[k], precision=3, suppress_small=True)} | {float(z[k]['mobile_base_calibration_valid'].mean()):.2f} |")
    old_fin = np.stack([fin[k] for k in paths if k != 'NEW'])
    d = fin["NEW"] - old_fin.mean(0)
    md.append(f"\nNew minus old mean: {np.array2string(d, precision=3, suppress_small=True)}  (old spread std: {np.array2string(old_fin.std(0), precision=3, suppress_small=True)}); position shift {np.linalg.norm(d[:3]) * 1000:.0f} mm.\n")

    # 4. attribution by colour matching
    new_stats = {h: chan_stats(allcrops["NEW"][h]) for h in HOLES}
    old_stats = {h: chan_stats(np.concatenate([allcrops[k][h] for k in paths if k != "NEW"])) for h in HOLES}
    to_new, to_old = colour_match(old_stats, new_stats), colour_match(new_stats, old_stats)
    S_new_oldlight = vision_scores(pred, paths["NEW"], data["NEW"], to_old)
    S_old_newlight = {k: vision_scores(pred, p, data[k], to_new) for k, p in paths.items() if k != "NEW"}
    md += ["\n## 4. Attribution: colour matching of the crops (rough light change), vision model only (max A / max B / held-min)\n", "| case | max A | max B | held-min |", "|---|---|---|---|"]
    a, b, o = tail(S_v["NEW"]); md.append(f"| NEW as recorded | {a:.2f} | {b:.2f} | {o:.2f} |")
    a, b, o = tail(S_new_oldlight); md.append(f"| NEW with old-demo colours | {a:.2f} | {b:.2f} | {o:.2f} |")
    for k in S_old_newlight:
        a0, b0, o0 = tail(S_v[k]); a, b, o = tail(S_old_newlight[k])
        md.append(f"| {k} as recorded -> with new-demo colours | {a0:.2f} -> {a:.2f} | {b0:.2f} -> {b:.2f} | {o0:.2f} -> {o:.2f} |")

    out = HERE / "results/new_demo_check"; out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    for col, (title, scores) in enumerate([("Vision reward", S_v), ("F/T-only reward", S_f)]):
        for r, h in enumerate(HOLES):
            a = ax[r, col]
            for k, p in scores.items():
                x = np.linspace(0, 1, len(p))
                a.plot(x, p[:, r], color="red" if k == "NEW" else ("tab:green" if k.startswith("eval") else "grey"), lw=2.5 if k == "NEW" else 1, label=k if k == "NEW" else None, alpha=1 if k == "NEW" else .6)
            if col == 0:
                x = np.linspace(0, 1, len(S_new_oldlight)); a.plot(x, S_new_oldlight[:, r], color="tab:blue", lw=2, ls="--", label="NEW with old colours")
            a.axhline(THR, color="k", ls=":", lw=.8); a.set_ylim(-0.02, 1.02); a.set_title(f"{title}: hole {h}"); a.set_xlabel("clip progress")
            a.legend(loc="lower right", fontsize=8)
    for r, h in enumerate(HOLES):                        # right column: first-vs-last crop pictures
        a = ax[r, 2]; a.axis("off")
        ref = [k for k in paths if k != "NEW"][0]; n, o = allcrops["NEW"][h], allcrops[ref][h]
        a.imshow(np.concatenate([np.concatenate([o[len(o) // 2], n[len(n) // 2]], 1), np.concatenate([o[-1], n[-1]], 1)], 0)); a.set_title(f"hole {h} crops: left {ref}, right NEW; top mid, bottom last", fontsize=9)
    fig.suptitle("New demo (red) vs old demos (green: unseen eval, grey: train), middle object", fontweight="bold"); fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
