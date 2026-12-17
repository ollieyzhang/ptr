#!/usr/bin/env python3
"""Latency of the cached image / language-guided models on this GPU (fp16, batch 1 and batch 3, random images, local files only).
Budget: the reward runs at 5 Hz = 200 ms per step for everything (e.g. 3 camera crops). Prints median ms per call.
Usage (repo root, car_assembly env): python <this file>
"""
import time
import numpy as np
import torch

dev = "cuda"
H = "local_files_only"


def bench(name, fn, n=30):
    try:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
        print(f"{name:55s} median {np.median(ts):7.1f} ms   p95 {np.percentile(ts, 95):7.1f} ms", flush=True)
    except Exception as e:   # noqa: BLE001
        print(f"{name:55s} FAILED: {type(e).__name__}: {str(e)[:120]}", flush=True)


@torch.no_grad()
def main():
    import torchvision
    from transformers import AutoModel, AutoProcessor, AutoModelForZeroShotObjectDetection
    for b in (1, 3):
        x = torch.randn(b, 3, 224, 280, device=dev, dtype=torch.half)
        m = torchvision.models.resnet18(); m.load_state_dict(torch.load("/home/yanzhang/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
        m = m.half().to(dev).eval()
        bench(f"ResNet18 (current), 224x280, batch {b}", lambda: m(x))
    for repo, size in (("google/siglip2-base-patch16-224", 224), ("openai/clip-vit-base-patch32", 224), ("facebook/dinov2-small", 224)):
        try:
            m = AutoModel.from_pretrained(repo, local_files_only=True, torch_dtype=torch.half).to(dev).eval()
        except Exception as e:   # noqa: BLE001
            print(repo, "load FAILED", str(e)[:150]); continue
        for b in (1, 3):
            x = torch.randn(b, 3, size, size, device=dev, dtype=torch.half)
            if hasattr(m, "get_image_features"):
                bench(f"{repo} image tower, batch {b}", lambda: m.get_image_features(pixel_values=x))
            else:
                bench(f"{repo}, batch {b}", lambda: m(pixel_values=x))
    try:
        p = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
        m = AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True).to(dev).eval()
        for (h, w) in ((480, 640), (800, 1066)):
            img = (np.random.rand(h, w, 3) * 255).astype(np.uint8)
            inp = p(images=img, text="a blue painted hole. a red painted hole.", return_tensors="pt", size={"shortest_edge": h, "longest_edge": max(w, 1333)}).to(dev)
            bench(f"Grounding DINO tiny fp32, {h}x{w}, batch 1", lambda: m(**inp), n=15)
    except Exception as e:   # noqa: BLE001
        print("Grounding DINO tiny FAILED", type(e).__name__, str(e)[:200])


if __name__ == "__main__":
    main()
