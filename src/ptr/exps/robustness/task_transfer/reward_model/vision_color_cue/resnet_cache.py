#!/usr/bin/env python3
"""Cache frozen ResNet18 (ImageNet, layer3) patch tokens of the hole crops, the ResNet counterpart of siglip_cache.py / siglip_cache_aug.py.
Tokens = the layer3 feature map (256 channels, stride 16) of the cropped, resized camera image, flattened to (frames, h*w, 256), float16.
Specs (tag: camera, crop box, resized input (H, W) -> token grid):
  resnet18_A    left wrist (272,134,464,326), 224x224 -> 14x14      objects: middle and large
  resnet18_Brw  right wrist (420,220,640,512), 288x224 -> 18x14     object: middle   (aspect ratio kept)
  resnet18_Bd   head (1060,657,1260,790), 224x336 -> 14x21          object: large    (aspect ratio kept)
  resnet18_Bd2  head (1020,597,1260,790), 224x272 -> 14x17          object: large    (the bigger hole B box, 1.24:1)
Plain copies for train + eval episodes, and N augmented copies (random but per-episode-fixed shift / scale / rotation, same seeds and recipe as siglip_cache_aug.py) for training.
Output: data/vision_color_cue/<tag>/{train_<obj>,eval_<obj>}/episode_NNN[_aug<m>].npy.  No training.
Usage (repo root, car_assembly env): python <this file> [--tags resnet18_A resnet18_Brw resnet18_Bd]
"""
import argparse
import zlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision
from siglip_cache import SETS, REPO

SPECS = {"resnet18_A": dict(cam="rgb_left_wrist", roi=(272, 134, 464, 326), hw=(224, 224), naug=3, sets=["train_middle", "train_large", "eval_middle", "eval_large"]),
         "resnet18_Brw": dict(cam="rgb_right_wrist", roi=(420, 220, 640, 512), hw=(288, 224), naug=2, sets=["train_middle", "eval_middle"]),
         "resnet18_Bd": dict(cam="rgb", roi=(1060, 657, 1260, 790), hw=(224, 336), naug=2, sets=["train_large", "eval_large"]),
         "resnet18_Bd2": dict(cam="rgb", roi=(1020, 597, 1260, 790), hw=(224, 272), naug=2, sets=["train_large", "eval_large"])}   # bigger hole B box, see HOLES["large_box2"]
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
dev = "cuda"


def load_encoder():
    m = torchvision.models.resnet18()
    m.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
    return m.to(dev).eval()


@torch.no_grad()
def tokens(m, imgs, bs=64):
    """imgs: list of (H, W, 3) uint8 RGB -> (N, h*w, 256) float16 layer3 tokens."""
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(((np.stack(imgs[i:i + bs]).astype(np.float32) / 255. - MEAN) / STD)).permute(0, 3, 1, 2).to(dev)
        x = m.maxpool(m.relu(m.bn1(m.conv1(x)))); x = m.layer3(m.layer2(m.layer1(x)))
        out.append(x.flatten(2).transpose(1, 2).half().cpu())
    return torch.cat(out).numpy()


def plain(frame, roi, hw):
    x0, y0, x1, y1 = roi; H, W = hw
    crop = frame[y0:y1, x0:x1]
    return cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC if max(H, W) > max(crop.shape[:2]) else cv2.INTER_AREA)


def warp_matrix(roi, hw, rng):
    x0, y0, x1, y1 = roi; H, W = hw
    w0, h0 = x1 - x0, y1 - y0
    s, dx, dy, th = rng.uniform(.8, 1.3), rng.uniform(-.25, .25), rng.uniform(-.25, .25), np.deg2rad(rng.uniform(-8, 8))
    c = np.array([(x0 + x1) / 2 + dx * s * w0, (y0 + y1) / 2 + dy * s * h0]); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    hw_, hh_ = s * w0 / 2, s * h0 / 2
    src = np.float32([c + R @ [-hw_, -hh_], c + R @ [hw_, -hh_], c + R @ [-hw_, hh_]])
    return cv2.getAffineTransform(src, np.float32([[0, 0], [W, 0], [0, H]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=list(SPECS))
    a = ap.parse_args()
    m = load_encoder()
    for tag in a.tags:
        sp = SPECS[tag]; H, W = sp["hw"]
        for name in sp["sets"]:
            root, only = SETS[name]
            out = REPO / "data/vision_color_cue" / tag / name; out.mkdir(parents=True, exist_ok=True)
            for ep in sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz")):
                if only and ep not in only:
                    continue
                need = [out / f"{ep}.npy"] + ([out / f"{ep}_aug{k}.npy" for k in range(sp["naug"])] if name.startswith("train") else [])
                if all(p.exists() for p in need):
                    continue
                frames = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[sp["cam"]]
                np.save(out / f"{ep}.npy", tokens(m, [plain(f, sp["roi"], sp["hw"]) for f in frames]))
                if name.startswith("train"):
                    for k in range(sp["naug"]):
                        rng = np.random.RandomState(zlib.crc32(f"{name}{ep}{k}".encode()))
                        M = warp_matrix(sp["roi"], sp["hw"], rng)
                        np.save(out / f"{ep}_aug{k}.npy", tokens(m, [cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for f in frames]))
                print(tag, name, ep, len(frames), flush=True)


if __name__ == "__main__":
    main()
