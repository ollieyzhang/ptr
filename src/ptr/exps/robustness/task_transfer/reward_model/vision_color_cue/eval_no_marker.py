#!/usr/bin/env python3
"""Reward models with and without the color markers (paint), both objects.
TARGET: Vision + F/T with the FROZEN attention of the vision-only model (data/vision_color_cue/fused_frozen_attn/<encoder>/<object>), for SigLIP2 and ResNet18 tokens.
For context, on the same episodes: vision-only, the jointly trained Vision + F/T (deploy[_resnet]) and the F/T-only per-hole model (runs_ft_all_conditions/ft_hole).
Conditions (whole raw episodes; per hole at P >= 0.85; whole task = both holes filled vs mean of the two outputs; accuracy, FP frames, FN frames, onset lag in frames [AUC]):
  markers      the evaluation episodes 000+001 (large: evaluation_teleop_training2; middle: evaluation_teleop2)
  no markers   color_markers/reward_model/place_<object>_cam/demos: large episodes 003+004 (the moving ones; 000-002 are static), middle episodes 000+001.
Tokens are recomputed here for both conditions through the same code path as the caches (same crop boxes). Writes ./results/no_marker.md.
Usage (repo root, car_assembly env): python <this file>
"""
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.classifier_common import FeatureScaler, causal_highpass_wrench, load_twist_wrench_episode
from src.ptr.rewards.place.insertion_gru import TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import auc, onset_lags, EVAL, THRESH
from siglip_cache import tokens as sig_tokens, REPO_ID
from resnet_cache import load_encoder, tokens as res_tokens, plain
from train_export_vision_ft import ft_features

V = REPO / "data/vision_color_cue"
CM = REPO / "src/ptr/exps/robustness/color_markers/reward_model"
SETS = {"large": {"markers": (EVAL["large"][0], ["episode_000", "episode_001"]), "no markers": (CM / "place_large_cam/demos", ["episode_003", "episode_004"])},
        "middle": {"markers": (EVAL["middle"][0], ["episode_000", "episode_001"]), "no markers": (CM / "place_middle_cam/demos", ["episode_000", "episode_001"])}}
# (encoder, object, hole) -> camera, crop box, input (siglip: size; resnet: (H, W))
FULL_A, B_MID, B_LARGE = [272, 134, 464, 326], [420, 220, 640, 512], [1060, 657, 1260, 790]
VIEW = {("siglip2", "large", "A"): ("rgb_left_wrist", FULL_A, 224), ("siglip2", "large", "B"): ("rgb", B_LARGE, 448),
        ("siglip2", "middle", "A"): ("rgb_left_wrist", FULL_A, 224), ("siglip2", "middle", "B"): ("rgb_right_wrist", B_MID, 224),
        ("resnet18", "large", "A"): ("rgb_left_wrist", [301, 177, 421, 297], (224, 224)), ("resnet18", "large", "B"): ("rgb", B_LARGE, (224, 336)),
        ("resnet18", "middle", "A"): ("rgb_left_wrist", FULL_A, (224, 224)), ("resnet18", "middle", "B"): ("rgb_right_wrist", B_MID, (288, 224))}
D_IN = {"siglip2": 768, "resnet18": 256}
dev = "cuda"


def metrics(ps, ys):
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
    for pp, yy in zip(ps, ys):
        l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"


def load_vft(path, d_in, use_ft):
    m = VisionFtModel(d_in=d_in, use_ft=use_ft).to(dev).eval(); m.load_state_dict(torch.load(path)); return m


def main():
    sig = AutoModel.from_pretrained(REPO_ID, local_files_only=True, dtype=torch.float16).to(dev).eval()
    res = load_encoder()
    rows = []
    for obj in ("large", "middle"):
        ft_run = sorted((REPO / f"data/place_{obj}_cam/runs_ft_all_conditions/ft_hole").glob("stateful_gru_wrench_enc_*"))[-1]
        ck = torch.load(ft_run / "model_final.pt", map_location="cpu", weights_only=False)
        ft_model = _build_model(ck["input_dim"], 2); ft_model.load_state_dict(ck["model_state_dict"]); ft_model.eval(); ft_scaler = FeatureScaler.load(ft_run / "scaler.pkl")
        scal = {"frozen": FeatureScaler.load(V / "fused_frozen_attn" / "siglip2" / obj / "scaler.pkl")}      # same scaler for both encoders? (fitted on the same training episodes)
        out = {}                                                                                                   # (family, condition) -> ({hole: P list}, {hole: Y list})
        for cond, (root, eps) in SETS[obj].items():
            for ep in eps:
                raw = root / "raw" / f"{ep}.npz"
                z = np.load(raw, allow_pickle=True)
                lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
                ft_raw = ft_features(raw)
                with torch.no_grad():
                    ep_ft = load_twist_wrench_episode(raw, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)["features"]
                    pf = torch.sigmoid(ft_model(torch.from_numpy(ft_scaler.transform(ep_ft).astype(np.float32)).unsqueeze(0)).squeeze(0)).numpy()
                    out.setdefault(("F/T only", cond), ({"A": [], "B": []}, {"A": [], "B": []}))
                    for h, j in (("A", 0), ("B", 1)):
                        out[("F/T only", cond)][0][h].append(pf[:, j]); out[("F/T only", cond)][1][h].append(lab[:, j])
                for enc in ("siglip2", "resnet18"):
                    x_ft = {}
                    for fam, dirp in (("frozen", V / "fused_frozen_attn" / enc / obj), ("joint", (V / "deploy" if enc == "siglip2" else V / "deploy_resnet") / obj)):
                        x_ft[fam] = torch.from_numpy(FeatureScaler.load(dirp / "scaler.pkl").transform(ft_raw).astype(np.float32)).to(dev)
                    for h, j in (("A", 0), ("B", 1)):
                        cam, roi, inp = VIEW[(enc, obj, h)]; x0, y0, x1, y1 = roi; frames = z[cam]
                        if enc == "siglip2":
                            tok = torch.from_numpy(sig_tokens(sig, [f[y0:y1, x0:x1] for f in frames], inp)).to(dev).float()
                        else:
                            tok = torch.from_numpy(res_tokens(res, [plain(f, tuple(roi), inp) for f in frames], 3 if False else 3) if False else res_tokens(res, [plain(f, tuple(roi), inp) for f in frames])).to(dev).float()
                        models = {"vision-only": (load_vft(V / "vision_only" / enc / obj / f"hole{h}.pt", D_IN[enc], False), None),
                                  "frozen vision-only attention + F/T": (load_vft(V / "fused_frozen_attn" / enc / obj / f"hole{h}.pt", D_IN[enc], True), "frozen"),
                                  "jointly trained Vision + F/T": (load_vft((V / ("deploy" if enc == "siglip2" else "deploy_resnet")) / obj / f"hole{h}.pt", D_IN[enc], True), "joint")}
                        for fam, (m, xk) in models.items():
                            with torch.no_grad():
                                p = torch.sigmoid(m(x_ft[xk] if xk else None, tok)[0]).cpu().numpy()
                            key = (f"{enc} {fam}", cond); out.setdefault(key, ({"A": [], "B": []}, {"A": [], "B": []}))
                            out[key][0][h].append(p); out[key][1][h].append(lab[:, j])
                print("done", obj, cond, ep, flush=True)
        for (fam, cond), (P, Y) in out.items():
            wp = [(a + b) / 2 for a, b in zip(P["A"], P["B"])]; wy = [a & b for a, b in zip(Y["A"], Y["B"])]
            rows.append((obj, fam, cond, metrics(P["A"], Y["A"]), metrics(P["B"], Y["B"]), metrics(wp, wy), sum(len(x) for x in P["A"])))
    md = ["Reward models with / without the color markers. Whole raw episodes; accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC]; whole task = both holes filled vs mean of the two outputs. "
          "markers = evaluation episodes 000+001; no markers = color_markers demos (large episodes 003+004, middle episodes 000+001).", "",
          "| Object | Model | Condition | Frames | Hole A | Hole B | Whole task |", "|---|---|---|---|---|---|---|"]
    order = ["frozen", "vision-only", "jointly", "F/T"]
    for obj in ("large", "middle"):
        for fam in sorted({r[1] for r in rows if r[0] == obj}, key=lambda f: (0 if "frozen" in f else 1 if "vision-only" in f else 2 if "jointly" in f else 3, f)):
            for cond in ("markers", "no markers"):
                r = next(r for r in rows if r[0] == obj and r[1] == fam and r[2] == cond)
                md.append(f"| {obj} | {'**' + fam + '**' if 'frozen' in fam else fam} | {cond} | {r[6]} | {r[3]} | {r[4]} | {r[5]} |")
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / "no_marker.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
