#!/usr/bin/env python3
"""Streaming latency ON CPU of the ResNet18 Vision + F/T reward (data/vision_color_cue/deploy_resnet/<object>), both holes per tick, batch 1, fp32, torch threads as given.
Per tick: crop + resize + normalize, frozen ResNet18 up to layer3 for each hole's crop, attention pooler + F/T wrench encoder + GRU step + sigmoid. The F/T features are the precomputed
scaled features of the replayed episode (their per-tick cost is a few ms at most and is measured inside the model step). Also compares the streaming scores with the offline
full-sequence scores of the same model (cached GPU tokens). Camera capture is NOT included.
Usage (repo root): python <this file> [--threads 4]
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torchvision
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.classifier_common import FeatureScaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import EVAL
from train_export_vision_ft import ft_features
from resnet_cache import plain, MEAN, STD


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads)
    enc = torchvision.models.resnet18(); enc.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth")); enc.eval()
    def tokens(img):
        x = torch.from_numpy(((img.astype(np.float32) / 255. - MEAN) / STD)).permute(2, 0, 1)[None]
        x = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x)))); x = enc.layer3(enc.layer2(enc.layer1(x)))
        return x.flatten(2).transpose(1, 2)
    for obj in ("middle", "large"):
        d = REPO / "data/vision_color_cue/deploy_resnet" / obj
        cfg = json.loads((d / "config.json").read_text()); scaler = FeatureScaler.load(d / "scaler.pkl")
        models = {}
        for h in "AB":
            m = VisionFtModel(d_in=256); m.load_state_dict(torch.load(d / f"hole{h}.pt", map_location="cpu")); models[h] = m.eval()
        root, eps = EVAL[obj]; ep = "episode_001"
        z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
        T = 150
        frames = {h: z[cfg["holes"][h]["camera"]][:T] for h in "AB"}
        x_ft = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{ep}.npz")).astype(np.float32))[:T]
        hid = {h: None for h in "AB"}; P, lat, enc_ms = [], [], []
        with torch.no_grad():
            for t in range(T):
                t0 = time.perf_counter(); probs = []; te = 0.
                for h in "AB":
                    c = cfg["holes"][h]
                    a0 = time.perf_counter(); tok = tokens(plain(frames[h][t], tuple(c["roi"]), tuple(c["input_hw"]))); te += time.perf_counter() - a0
                    logit, hid[h], _, _ = models[h].step(x_ft[t:t + 1], tok, hid[h]); probs.append(float(torch.sigmoid(logit)))
                P.append(probs); lat.append((time.perf_counter() - t0) * 1e3); enc_ms.append(te * 1e3)
            off = {}
            for h in "AB":
                tok = torch.from_numpy(np.load(REPO / "data/vision_color_cue" / cfg["holes"][h].get("tag", {"A": "resnet18_A", "B": "resnet18_Brw" if obj == "middle" else "resnet18_Bd"}[h]) / f"eval_{obj}" / f"{ep}.npy")[:T]).float()
                off[h] = torch.sigmoid(models[h](x_ft, tok)[0]).numpy()
        P = np.array(P)
        print(f"{obj}, {a.threads} CPU threads, both holes per tick: total median {np.median(lat[10:]):.0f} ms, p95 {np.percentile(lat[10:], 95):.0f}, max {np.max(lat[10:]):.0f} "
              f"(ResNet18 crops {np.median(enc_ms[10:]):.0f} ms of it) | streaming vs offline max |dP| A {np.abs(P[:, 0] - off['A']).max():.3f} B {np.abs(P[:, 1] - off['B']).max():.3f}")
    print("budget 200 ms per step at 5 Hz")


if __name__ == "__main__":
    main()
