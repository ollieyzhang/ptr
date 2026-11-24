#!/usr/bin/env python3
"""Vision + F/T success classifier per hole, trained on the MIDDLE object's pooled demos (training_all_conditions: base + gains + grasping pose, 31 episodes), tested on the middle
evaluation episodes 000+001 (same object) and on the large evaluation episodes 000+001 (transfer, no retraining).
Per hole: [vision] frozen SigLIP2 tokens -> attention pooler (2 queries, 128-d, as attn_head_mv.Pool) -> 256-d; [F/T] the per-frame twist + 40-sample wrench features of the existing F/T
pipeline (high-pass wrench, scaler fitted on the training episodes) -> the F/T model's wrench encoder (TCN) -> LayerNorm -> Linear 64; concatenated -> GRU(128) -> Linear -> sigmoid.
Variants: plain (vision always on) and vdrop (vision branch zeroed for a random 30% of training steps, so the F/T path can work alone).
Cameras: hole A = left wrist on both objects; hole B = right wrist on the middle object, head camera crop (200x133) on the large object (large right wrist view also shown as an extra).
Training: BCE on the hole label inside the clean_contact clips, augmented token copies, token-grid shift, attention entropy penalty 0.01, 50 epochs, AdamW 1e-3 cosine, seed 42.
Whole task = both holes labelled filled vs mean of the two outputs >= 0.85; per hole at P >= 0.85; whole raw episodes. Cell: accuracy, FP, FN, onset lag (frames) [AUC].
Writes ./results/vision_ft.md and data/vision_color_cue/runs/vft_*.pt. Usage (repo root, car_assembly env): python <this file>
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[7]))
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, _build_model, fit_scaler
from attn_head import shift_grid, clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH
from attn_head_mv import Pool

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
V = REPO / "data/vision_color_cue"
dev = "cuda"
# hole -> (training token cache, n aug copies, label column)
TRAIN = {"A": (V / "siglip2_A", 3, 0), "B": (V / "siglip2_Brw", 2, 1)}
# (test object, hole) -> token cache of the eval set (and a tag)
EVTOK = {("middle", "A"): V / "siglip2_A" / "eval_middle", ("middle", "B"): V / "siglip2_Brw" / "eval_middle",
         ("large", "A"): V / "siglip2_A" / "eval_large", ("large", "B"): V / "siglip2_Bd" / "eval_large", ("large", "Brw"): V / "siglip2_Brw" / "eval_large"}


def ft_features(raw):
    ep = load_twist_wrench_episode(raw, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    return ep["features"].astype(np.float32)


class VFT(nn.Module):
    def __init__(s, d=128, d_ft=64):
        super().__init__()
        s.enc = _build_model(246, 1)                       # only its wrench encoder (+ twist passthrough) is used
        s.ft = nn.Sequential(nn.LayerNorm(36), nn.Linear(36, d_ft), nn.ReLU())
        s.pool = Pool(d=d, K=2)
        s.gru, s.out = nn.GRU(2 * d + d_ft, d, batch_first=True), nn.Linear(d, 1)
        for p in list(s.enc.gru.parameters()) + list(s.enc.output_fc.parameters()) + list(s.enc.input_proj.parameters()):
            p.requires_grad_(False)

    def forward(s, x_ft, tok=None):
        f = s.ft(s.enc._encode_wrench(x_ft))
        if tok is None:
            v, att = torch.zeros(x_ft.shape[0], 256, device=x_ft.device), None
        else:
            v, att = s.pool(tok)
        o, _ = s.gru(torch.cat([v, f], 1)[None])
        return s.out(o[0]).squeeze(-1), att


def main():
    # F/T features for every episode that is used
    mid_eps = sorted(p.stem for p in (V / "siglip2_A" / "train_middle").glob("episode_???.npy"))
    raw_tr = {ep: ft_features(ROOTS["middle"] / "raw" / f"{ep}.npz") for ep in mid_eps}
    scaler = fit_scaler(list(raw_tr.values()), clip_value=SCALER_CLIP_VALUE)
    tr_ft = {ep: torch.from_numpy(scaler.transform(f).astype(np.float32)).to(dev) for ep, f in raw_tr.items()}
    ev_ft, ev_lab = {}, {}
    for obj, (root, eps) in EVAL.items():
        for ep in eps:
            ev_ft[(obj, ep)] = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{ep}.npz")).astype(np.float32)).to(dev)
            ev_lab[(obj, ep)] = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
    preds = {}          # (variant, mode, test key, ep) -> P arrays per hole
    for hole in ("A", "B"):
        cache, naug, col = TRAIN[hole]
        data = []
        for ep in mid_eps:
            y = np.load(ROOTS["middle"] / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32)
            paths = [cache / "train_middle" / f"{ep}.npy"] + [cache / "train_middle" / f"{ep}_aug{k}.npy" for k in range(naug)]
            data.append((ep, paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(ROOTS["middle"], ep, len(y))).to(dev)))
        for variant, vdrop in (("plain", 0.0), ("vdrop", 0.3)):
            torch.manual_seed(42); rng = np.random.RandomState(42)
            model = VFT().to(dev)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50 * len(data))
            for epoch in range(50):
                model.train(); tot = 0.
                for i in rng.permutation(len(data)):
                    ep, paths, y, m = data[i]
                    tok = torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float()
                    tok = shift_grid(tok, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)), 14)
                    lg, att = model(tr_ft[ep], None if rng.rand() < vdrop else tok)
                    loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
                    if att is not None:
                        loss = loss + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
                if epoch % 25 == 0 or epoch == 49:
                    print(f"hole {hole} {variant}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
            model.eval(); torch.save(model.state_dict(), V / "runs" / f"vft_hole{hole}_{variant}.pt")
            tests = [(("middle", hole), "vision on"), (("large", "B" if hole == "B" else "A"), "vision on")]
            if hole == "B":
                tests.append((("large", "Brw"), "vision on"))
            if variant == "vdrop":
                tests += [(("middle", hole), "F/T only"), (("large", hole), "F/T only")]
            for (obj, h), mode in tests:
                for ep in EVAL[obj][1]:
                    with torch.no_grad():
                        tok = None if mode == "F/T only" else torch.from_numpy(np.load(EVTOK[(obj, h)] / f"{ep}.npy")).to(dev).float()
                        lg, _ = model(ev_ft[(obj, ep)], tok)
                    preds[(variant, mode, obj, h, ep, hole)] = torch.sigmoid(lg).cpu().numpy()
    def cell(ps, ys):
        p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
        lags, miss = [], 0
        return p, y, pos
    def fmt(ps, ys, per):
        p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
        for pp, yy in per:
            l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
        lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
        return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
    rows = [("plain", "vision on", "middle", "B"), ("vdrop", "vision on", "middle", "B"), ("vdrop", "F/T only", "middle", "B"),
            ("plain", "vision on", "large", "B"), ("vdrop", "vision on", "large", "B"), ("vdrop", "F/T only", "large", "B"),
            ("plain", "vision on", "large", "Brw"), ("vdrop", "vision on", "large", "Brw")]
    md = ["Vision + F/T per hole (SigLIP2 attention pooler + F/T wrench encoder + GRU), trained on the middle object's pooled demos (31 episodes). Whole raw episodes 000+001. Cell: accuracy, FP frames, "
          "FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]. Whole task = both holes filled vs mean of the two outputs >= 0.85. 'vision' = hole A left wrist; "
          "hole B right wrist (middle) / head crop (large; Brw = large right wrist as an extra).", "",
          "| Test set | Variant, input | Hole A | Hole B | Whole task |", "|---|---|---|---|---|"]
    for variant, mode, obj, hb in rows:
        ha = "A"
        eps = EVAL[obj][1]
        cellA = [preds[(variant, mode, obj, ha, ep, "A")] for ep in eps]; cellB = [preds[(variant, mode, obj, hb, ep, "B")] for ep in eps]
        if mode == "F/T only" and (variant, mode, obj, ha, eps[0], "A") not in preds:
            continue
        yA = [ev_lab[(obj, ep)][:, 0] for ep in eps]; yB = [ev_lab[(obj, ep)][:, 1] for ep in eps]
        whole_p = [(a + b) / 2 for a, b in zip(cellA, cellB)]; whole_y = [ya & yb for ya, yb in zip(yA, yB)]
        label = f"{obj} ({'same object' if obj == 'middle' else 'transfer'})" + (", B from large right wrist" if hb == "Brw" else "")
        md.append(f"| {label} | {variant}, {mode} | {fmt(cellA, yA, list(zip(cellA, yA)))} | {fmt(cellB, yB, list(zip(cellB, yB)))} | {fmt(whole_p, whole_y, list(zip(whole_p, whole_y)))} |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "vision_ft.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
