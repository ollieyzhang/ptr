#!/usr/bin/env python3
"""Online (streaming) latency of the vision success classifier: one frame per step, GRU state carried over, batch size 1.
Per step: crop + resize + normalize on the CPU, copy to GPU, frozen SigLIP2 (fp16), attention module + GRU step + output (fp32). Camera capture / image decoding are NOT included.
Setups: large = hole A (left wrist, 224 px) + hole B (head camera crop 200x133 at 448 px); middle = hole A (left wrist, 224 px) + hole B (right wrist, 224 px).
Also checks that the streaming scores equal the offline scores of the same model on the first 150 frames of evaluation episode 001.
Usage (repo root, car_assembly env): python <this file>
"""
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel
from attn_head import AttnGRU
from siglip_cache import preprocess, REPO_ID
from swap_head import pooled
from cross_hole import CFG

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
ROOTS = {"large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2"}
VIEW = {("large", "A"): ("rgb_left_wrist", (272, 134, 464, 326), 224), ("large", "B"): ("rgb", (1060, 657, 1260, 790), 448),
        ("middle", "A"): ("rgb_left_wrist", (272, 134, 464, 326), 224), ("middle", "B"): ("rgb_right_wrist", (420, 220, 640, 512), 224)}
OFFLINE = {("large", "A"): "attn_siglip2_A_aug_holeA_train_large_test_large_episode_001.npz", ("large", "B"): "attn_siglip2_Bd_crop133_holeB_train_large_test_large_episode_001.npz",
           ("middle", "A"): "attn_siglip2_A_aug_holeA_train_middle_test_middle_episode_001.npz", ("middle", "B"): "attn_mv_holeB_right_wrist_only_test_middle_rw_episode_001.npz"}


def sync():
    torch.cuda.synchronize()


@torch.no_grad()
def main():
    enc = AutoModel.from_pretrained(REPO_ID, local_files_only=True, dtype=torch.float16).cuda().eval()
    for obj in ("large", "middle"):
        frames = {}
        for h in "AB":
            cam = VIEW[(obj, h)][0]
            if cam not in frames:
                frames[cam] = np.load(ROOTS[obj] / "raw" / "episode_001.npz", allow_pickle=True)[cam][:170]
        mods, state = {}, {}
        for h in "AB":
            m = AttnGRU(grid=CFG[obj][h][2]).cuda().eval(); m.load_state_dict(torch.load(CFG[obj][h][1])); mods[h] = m; state[h] = None
        times = {"prep": [], "encoder": [], "head": [], "total": []}; P = {"A": [], "B": []}
        for t in range(170):
            sync(); t_all = time.perf_counter(); tp = te = th = 0.
            for h in "AB":
                cam, (x0, y0, x1, y1), size = VIEW[(obj, h)]
                a = time.perf_counter(); px = preprocess([frames[cam][t][y0:y1, x0:x1]], size).cuda().half(); sync(); b = time.perf_counter()
                tok = enc.vision_model(pixel_values=px, interpolate_pos_encoding=size != 224).last_hidden_state.float(); sync(); c = time.perf_counter()
                f = pooled(mods[h], tok); o, state[h] = mods[h].gru(f[None], state[h]); p = torch.sigmoid(mods[h].out(o[0]).squeeze(-1)); sync(); d = time.perf_counter()
                tp += b - a; te += c - b; th += d - c; P[h].append(float(p))
            if t >= 20:
                for k, v in zip(times, (tp, te, th, time.perf_counter() - t_all)):
                    times[k].append(v * 1e3)
        ms = lambda k: f"median {np.median(times[k]):5.1f} ms, p95 {np.percentile(times[k], 95):5.1f}, max {np.max(times[k]):5.1f}"
        print(f"\n{obj} object, both holes per step (A + B), batch 1, fp16 encoder:")
        for k, name in (("prep", "CPU crop+resize+normalize+copy"), ("encoder", "SigLIP2 encoder"), ("head", "attention + GRU step + output"), ("total", "TOTAL per step")):
            print(f"  {name:32s} {ms(k)}")
        for h in "AB":
            off = np.load(V := REPO / "data/vision_color_cue/runs" / OFFLINE[(obj, h)])["p"][:150]
            print(f"  streaming vs offline scores, hole {h}, first 150 frames: max abs diff {np.max(np.abs(np.array(P[h][:150]) - off)):.4f}")
    print("\nlatency budget at 5 Hz = 200 ms per frame")


if __name__ == "__main__":
    main()
