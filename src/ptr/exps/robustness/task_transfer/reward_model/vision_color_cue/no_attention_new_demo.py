#!/usr/bin/env python3
"""Test the EXISTING no-attention models (no training) on the new demo: data/vision_color_cue/no_attention_ablation/resnet18/<family>/middle/hole{A,B}.pt,
trained on training_all_conditions with augmented token caches. Families: vft_no_attention (Vision + F/T, mean+max pooling), vft_attention (same recipe with the learned attention),
v_no_attention / v_attention (vision-only). The F/T scaler is refitted exactly as no_attention_ablation.py does (same training episodes). Reference lines: deployed fused model
(frozen attention pooler + F/T GRU) and the F/T-only model. Crops = the same boxes as training (A 272,134,464,326; B 420,220,640,512).
Writes results/new_demo_check/no_attention_new_demo.{md,png}. Usage (repo root, GPU): PYTHONPATH=. .venv/bin/python <this file>"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[6])); sys.path.insert(0, str(HERE))
from attn_head import ROOTS  # noqa: E402
from no_attention_ablation import V, build  # noqa: E402
from resnet_cache import load_encoder, plain, tokens as res_tokens  # noqa: E402
from train_export_vision_ft import ft_features  # noqa: E402
from train_vision_only import ENC  # noqa: E402
from src.ptr.exps.robustness.task_transfer.reward_model.vision_color_cue.new_vs_old_check import FT_RUN, NEW, VISION_RUN, ft_scores, vision_scores  # noqa: E402
from src.ptr.rewards.place.ft_hole_gru import FtHoleGruPredictor  # noqa: E402
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, fit_scaler  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import AttnFtResnetPredictor  # noqa: E402

import no_attention_ablation as _na, resnet_cache as _rc  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
_na.dev = _rc.dev = dev                    # these modules hard-code "cuda"; the .venv torch may be CPU-only
BOX = {"A": ([272, 134, 464, 326], (224, 224), "rgb_left_wrist"), "B": ([420, 220, 640, 512], (288, 224), "rgb_right_wrist")}
FAMS = {"vft_no_attention": ("Vision+F/T, NO attention (mean+max)", True, "no attention"), "vft_attention": ("Vision+F/T, attention (same recipe)", True, "attention"),
        "v_no_attention": ("Vision-only, NO attention", False, "no attention"), "v_attention": ("Vision-only, attention", False, "attention")}
root = ROOTS["middle"]
eps = sorted(p.stem for p in (V / ENC["resnet18"]["tag"]["A"] / "train_middle").glob("episode_???.npy"))
scaler = fit_scaler([ft_features(root / "raw" / f"{e}.npz") for e in eps], clip_value=SCALER_CLIP_VALUE)
res = load_encoder()
models = {}
for fam, (_, use_ft, pool) in FAMS.items():
    for h in "AB":
        m = build(256, use_ft, pool); m.load_state_dict(torch.load(V / "no_attention_ablation/resnet18" / fam / "middle" / f"hole{h}.pt", map_location=dev)); models[(fam, h)] = m.eval()


@torch.no_grad()
def score(path, neutral=False):
    z = np.load(path, allow_pickle=True); x = torch.from_numpy(scaler.transform(ft_features(Path(path))).astype(np.float32)).to(dev)
    toks = {h: torch.from_numpy(res_tokens(res, [plain(f, BOX[h][0], BOX[h][1]) for f in z[BOX[h][2]]])).to(dev).float() for h in "AB"}
    x = torch.zeros_like(x) if neutral else x      # neutral F/T: z-scored F/T = 0, only the camera speaks
    return {fam: np.stack([torch.sigmoid(models[(fam, h)](x if FAMS[fam][1] else None, toks[h])[0]).cpu().numpy() for h in "AB"], 1) for fam in FAMS}


def stats(p):
    m = p.min(1); held = max((m[i:i + 5].min() for i in range(max(len(m) - 4, 1))), default=0.)
    def first(v): i = np.flatnonzero(v >= 0.85); return f"{i[0] / len(v):.2f}" if len(i) else "never"
    def drops(v):
        n, up = 0, False
        for a in v:
            if a >= 0.85: up = True
            elif a < 0.5 and up: n += 1; up = False
        return n
    return f"{p[:, 0].max():.2f} / {p[:, 1].max():.2f}", f"{held:.2f}", f"{first(p[:, 0])} / {first(p[:, 1])}", f"{drops(p[:, 0])} / {drops(p[:, 1])}"


clips = {"NEW": Path(NEW)}
for p in sorted(Path("data/place_middle_cam/episodes/evaluation_teleop2/dataset").glob("*_clean_contact.npz")):
    if np.load(p)["success"].mean() > 0.1: clips[f"eval {p.name[8:11]}_{p.name[12:17]}"] = p
S = {k: score(p) for k, p in clips.items()}
vis = AttnFtResnetPredictor(VISION_RUN, device=dev); ftp = FtHoleGruPredictor(FT_RUN)
S["NEW"].update({f"{k}|F/T neutral": v for k, v in score(clips["NEW"], neutral=True).items() if FAMS[k][1]})
S["NEW"]["deployed"] = vision_scores(vis, clips["NEW"], np.load(clips["NEW"], allow_pickle=True)); S["NEW"]["ft"] = ft_scores(ftp, clips["NEW"])
md = ["# Existing no-attention models on the new demo (middle object, no training)\n", "Peaks over the clip; held-min = best min(A,B) held 5 steps; drops = falls below 0.5 after >= 0.85.\n",
      "| clip | model | max P (A / B) | held-min | first P>=0.85 (A / B) | drops (A / B) |", "|---|---|---|---|---|---|"]
for k in clips:
    for fam in list(FAMS) + (["vft_no_attention|F/T neutral", "vft_attention|F/T neutral", "deployed", "ft"] if k == "NEW" else []):
        name = FAMS[fam][0] if fam in FAMS else (FAMS[fam.split("|")[0]][0] + ", F/T input NEUTRAL" if "|" in fam else None) or {"deployed": "DEPLOYED fused (frozen attention + F/T GRU)", "ft": "F/T-only"}[fam]
        md.append(f"| {k} | {name} | " + " | ".join(stats(S[k][fam])) + " |")
out = HERE / "results/new_demo_check"; (out / "no_attention_new_demo.md").write_text("\n".join(md) + "\n"); print("\n".join(md))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True); cols = {"vft_no_attention|F/T neutral": "r", "vft_attention|F/T neutral": "m", "vft_no_attention": "tab:red", "vft_attention": "tab:purple", "v_no_attention": "tab:orange", "v_attention": "tab:brown", "deployed": "k", "ft": "tab:blue"}
for r, h in enumerate("AB"):
    for fam, p in S["NEW"].items():
        ax[r].plot(p[:, r], color=cols[fam], lw=2.5 if fam == "vft_no_attention" else 1.3, ls="--" if fam in ("deployed", "ft") else "-", label=(FAMS[fam][0] if fam in FAMS else {"deployed": "deployed fused", "ft": "F/T-only"}.get(fam, fam)), **({"alpha": .0} if "|" in fam else {}))
    ax[r].axhline(0.85, color="k", ls=":", lw=.8); ax[r].set_ylabel(f"P({h})"); ax[r].set_title(f"Hole {h}, new demo", fontweight="bold")
ax[0].legend(fontsize=8, ncol=2); ax[1].set_xlabel("frame"); fig.tight_layout(); fig.savefig(out / "no_attention_new_demo.png", dpi=105)
