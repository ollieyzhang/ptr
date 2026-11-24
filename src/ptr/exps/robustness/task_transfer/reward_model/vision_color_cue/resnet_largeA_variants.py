#!/usr/bin/env python3
"""Large object, hole A, ResNet18 vision-only: which change puts the attention on the blue patch? (baseline: layer3 tokens of the 192x192 ROI at 224x224, ~46% of the attention on the paint.)
Variants (all: frozen ImageNet ResNet18 -> tokens -> 2-query attention pooler -> GRU, vision-only, same augmentation/recipe as train_vision_only.py):
  base   layer3 (256-d), ROI (272,134,464,326) -> 224x224  -> 14x14 tokens   [reference, from resnet18_A]
  l2     layer2 (128-d, stride 8), same crop and size      -> 28x28 tokens
  x336   layer3, same crop resized to 336x336              -> 21x21 tokens
  tight  layer3, box (301,177,421,297) = 120x120 centred on where SigLIP2's attention sits on the patch (x 361, y 237) -> 224x224 -> 14x14 tokens
Per variant: token cache (plain + 3 augmented copies for train_large, plain for eval_large) in data/vision_color_cue/resnet18_Alarge_<variant>/, training, accuracy / FP / FN / lag at P >= 0.85 [AUC]
on large evaluation episodes 000+001 (whole raw episodes), and the share of attention on the blue paint (mask for measuring only).
Writes ./results/resnet_largeA_variants.md and images/largeA_tight_box.png.  Usage (repo root, car_assembly env): python <this file>
"""
import sys
import zlib
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH
from siglip_cache import SETS
from resnet_cache import load_encoder, plain, warp_matrix, MEAN, STD
from train_export_vision_ft_resnet import shift2d

V = REPO / "data/vision_color_cue"
dev = "cuda"
FULL = (272, 134, 464, 326)
VARIANTS = {"base": dict(roi=FULL, hw=(224, 224), layer=3), "l2": dict(roi=FULL, hw=(224, 224), layer=2),
            "x336": dict(roi=FULL, hw=(336, 336), layer=3), "tight": dict(roi=(301, 177, 421, 297), hw=(224, 224), layer=3)}
CAM = "rgb_left_wrist"


@torch.no_grad()
def tokens(m, imgs, layer, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(((np.stack(imgs[i:i + bs]).astype(np.float32) / 255. - MEAN) / STD)).permute(0, 3, 1, 2).to(dev)
        x = m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))
        if layer == 3:
            x = m.layer3(x)
        out.append(x.flatten(2).transpose(1, 2).half().cpu())
    return torch.cat(out).numpy()


def build_cache(enc, name, v, spec):
    out = V / f"resnet18_Alarge_{name}"
    H, W = spec["hw"]
    for split in ("train_large", "eval_large"):
        root, only = SETS[split]; d = out / split; d.mkdir(parents=True, exist_ok=True)
        for ep in sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz")):
            if only and ep not in only:
                continue
            need = [d / f"{ep}.npy"] + ([d / f"{ep}_aug{k}.npy" for k in range(3)] if split.startswith("train") else [])
            if all(p.exists() for p in need):
                continue
            frames = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[CAM]
            np.save(d / f"{ep}.npy", tokens(enc, [plain(f, spec["roi"], spec["hw"]) for f in frames], spec["layer"]))
            if split.startswith("train"):
                for k in range(3):
                    M = warp_matrix(spec["roi"], spec["hw"], np.random.RandomState(zlib.crc32(f"{split}{ep}{k}".encode())))
                    np.save(d / f"{ep}_aug{k}.npy", tokens(enc, [cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for f in frames], spec["layer"]))
    print("cache ready:", name, flush=True)
    return out


def blue_mask(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 100) & (h <= 130) & (s >= 110) & (v >= 40)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))


def main():
    enc = load_encoder()
    root = ROOTS["large"]; ev_root, ev_eps = EVAL["large"]
    rows, att_rows = [], []
    # one picture to check the tight box
    z = np.load(ev_root / "raw" / "episode_001.npz", allow_pickle=True)[CAM]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    for a, t in zip(ax, [20, 84, 104, 160]):
        x0, y0, x1, y1 = VARIANTS["tight"]["roi"]; a.imshow(z[t][100:340, 230:480]); a.add_patch(plt.Rectangle((x0 - 230, y0 - 100), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=2)); a.set_title(f"large ep001 f{t}: tight box (yellow)", fontsize=8); a.axis("off")
    (HERE / "images").mkdir(exist_ok=True); fig.tight_layout(); fig.savefig(HERE / "images/largeA_tight_box.png", dpi=60); plt.close(fig)
    for name, spec in VARIANTS.items():
        tag_dir = (V / "resnet18_A") if name == "base" else build_cache(enc, name, name, spec)
        H, W = spec["hw"]; s = 8 if spec["layer"] == 2 else 16; gh, gw = H // s + (0 if H % s == 0 else 1), W // s + (0 if W % s == 0 else 1)
        gh, gw = int(np.ceil(H / s)), int(np.ceil(W / s))
        d_in = 128 if spec["layer"] == 2 else 256
        eps = sorted(p.stem for p in (tag_dir / "train_large").glob("episode_???.npy"))
        data = []
        for ep in eps:
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, 0].astype(np.float32)
            paths = [tag_dir / "train_large" / f"{ep}.npy"] + [tag_dir / "train_large" / f"{ep}_aug{k}.npy" for k in range(3)]
            data.append((paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
        torch.manual_seed(42); rng = np.random.RandomState(42)
        model = VisionFtModel(d_in=d_in, use_ft=False).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50 * len(data))
        for epoch in range(50):
            model.train(); tot = 0.
            for i in rng.permutation(len(data)):
                paths, y, m = data[i]
                x = torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float()
                assert x.shape[1] == gh * gw, (x.shape, gh, gw)
                lg, att = model(None, shift2d(x, gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2))))
                loss = F.binary_cross_entropy_with_logits(lg[m], y[m]) + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if epoch % 25 == 0 or epoch == 49:
                print(f"{name}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
        model.eval(); (V / "vision_only_variants" / name).mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), V / "vision_only_variants" / name / "largeA.pt")
        ps, ys, tot_a, q1, q2, base = [], [], [], [], [], []
        for ep in ev_eps:
            x = torch.from_numpy(np.load(tag_dir / "eval_large" / f"{ep}.npy")).to(dev).float()
            with torch.no_grad():
                lg, att = model(None, x)
            ps.append(torch.sigmoid(lg).cpu().numpy()); ys.append(np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, 0] >= 1)
            att = att.cpu().numpy(); frames = np.load(ev_root / "raw" / f"{ep}.npz", allow_pickle=True)[CAM]; x0, y0, x1, y1 = spec["roi"]
            for t in range(0, len(frames), 3):
                mk = blue_mask(frames[t][y0:y1, x0:x1]).astype(np.float32)
                rt = (cv2.resize(mk, (gw, gh), interpolation=cv2.INTER_AREA) >= 0.3).reshape(-1)
                if rt.sum():
                    tot_a.append(att[t].mean(0)[rt].sum()); q1.append(att[t, 0][rt].sum()); q2.append(att[t, 1][rt].sum()); base.append(rt.mean())
        p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
        for pp, yy in zip(ps, ys):
            l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
        lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
        line = (f"| {name} | {spec['roi']} | layer{spec['layer']} {gh}x{gw} tokens ({d_in}-d) | {100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}] | "
                f"{100 * np.mean(tot_a):.0f}% (median {100 * np.median(tot_a):.0f}%) | {100 * np.mean(q1):.0f}% / {100 * np.mean(q2):.0f}% | {100 * np.mean(base):.0f}% |")
        rows.append(line); print(line, flush=True)
    md = ["Large hole A, ResNet18 vision-only. Accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC], whole raw large evaluation episodes 000+001; attention on the blue paint "
          "(mean of the 2 queries, every 3rd frame; mask for measuring only).", "", "| Variant | Crop box | Tokens | Result | Attention on paint | Query 1 / 2 | Paint tokens = share of crop |", "|---|---|---|---|---|---|---|", *rows]
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / "resnet_largeA_variants.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
