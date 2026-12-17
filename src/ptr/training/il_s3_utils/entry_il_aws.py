#!/usr/bin/env python3
"""Container entry point of the imitation-learning AWS jobs (it also runs locally): expand an experiment plan, run every experiment on its share of the GPUs, collect a summary.

    python src/ptr/training/il_s3_utils/entry_il_aws.py --plan plan.json --channel_root <dir with one folder per task> --out_root <output dir>

Plan (JSON; see example_plan.json):
    name                     label of the plan
    tasks                    {task: {"channel": <folder under channel_root>, "s3": <S3 prefix of that task's cache, used by the launcher>}}   one cache (mmt_online_il.py build-cache) per task
    fixed                    arguments of mmt_online_il_dp.py shared by all experiments (epochs, batch, lr, eval_every, save_every, ...)
    grid                     {key: [values]}; the experiments are the product. Keys: task, modality, seed, backbone, n_train_eps, or any other mmt_online_il_dp.py argument (e.g. aug_pad)
    experiments              optional explicit list of dicts (same keys) instead of / in addition to the grid
    gpus_per_experiment      1 (default): up to <number of GPUs> experiments run at the same time, one per GPU. k > 1: each experiment is data-parallel over k GPUs (torchrun), floor(N/k) at a time
    regression               true: train the regression probe (mmt_online_il_reg.py) on every finished diffusion run; regression_args: {epochs: ..} extra arguments for it
modality (low-dim state = tip pose + gripper, except for visiononly):
    vision   cameras + tip pose/gripper state      visiononly   cameras only, NO state (--no_state)      ft    force/torque + state, no cameras      both    cameras + force/torque + state      proprio    state only (no cameras)
Outputs per experiment under <out_root>/<experiment name>/: config.json, train_log.jsonl, best.pt, last.pt, epoch_XXXX.pt (--save_every), stdout.log, reg/ (probe); plus <out_root>/summary.{json,csv}
with the best seed per setting. Seed selection by validation error is only a first filter: closed-loop success in the simulator decides (mmt_online_il_sim_client.py).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[4]                  # repo root (also /opt/ml/code in the container)
TRAIN_DIR = CODE_ROOT / "src/ptr/training"
MODALITY_ARGS = {"vision": [], "visiononly": ["--no_state"], "ft": ["--cameras", "--use_ft"], "both": ["--use_ft"], "proprio": ["--cameras"]}
GROUP_KEYS_EXCLUDED = {"seed"}


def expand_plan(plan: dict) -> list[dict]:
    """The experiments of a plan as dicts with a unique ``name``."""
    experiments = [dict(e) for e in plan.get("experiments", [])]
    grid = plan.get("grid") or {}
    if grid:
        keys = list(grid)
        experiments += [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    if not experiments:
        raise ValueError("the plan has neither a grid nor experiments")
    tasks = plan["tasks"]
    for e in experiments:
        e.setdefault("task", next(iter(tasks)))
        e.setdefault("modality", "vision")
        e.setdefault("seed", 0)
        if e["task"] not in tasks:
            raise ValueError(f"experiment task {e['task']!r} is not in the plan's tasks {list(tasks)}")
        if e["modality"] not in MODALITY_ARGS:
            raise ValueError(f"modality {e['modality']!r} not in {list(MODALITY_ARGS)}")
        short = {"backbone": lambda v: str(v), "n_train_eps": lambda v: f"n{v}"}
        parts = [e["task"], e["modality"]] + [short.get(k, lambda v, k=k: f"{k}{v}")(v) for k, v in sorted(e.items()) if k not in {"task", "modality", "seed", "name"}] + [f"s{e['seed']}"]
        e.setdefault("name", "_".join(str(p).replace("/", "-") for p in parts))
    names = [e["name"] for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("experiment names are not unique")
    return experiments


def experiment_command(e: dict, plan: dict, channel_root: Path, out_root: Path, gpus: int) -> list[str]:
    script = str(TRAIN_DIR / "mmt_online_il_dp.py")
    launcher = [sys.executable, script] if gpus == 1 else [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}", script]
    args = {**plan.get("fixed", {}), **{k: v for k, v in e.items() if k not in {"task", "modality", "name"}}}
    cmd = launcher + ["--cache_dir", str(channel_root / plan["tasks"][e["task"]]["channel"]), "--out_dir", str(out_root / e["name"])]
    for key, value in args.items():
        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
        elif isinstance(value, (list, tuple)):
            cmd += [flag, *map(str, value)]
        else:
            cmd += [flag, str(value)]
    return cmd + MODALITY_ARGS[e["modality"]]


def run_experiment(e: dict, plan: dict, channel_root: Path, out_root: Path, gpu_ids: list[int]) -> dict:
    run_dir = out_root / e["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)), "PYTHONUNBUFFERED": "1"}
    t0, status = time.time(), {"name": e["name"], "gpus": gpu_ids}
    with (run_dir / "stdout.log").open("w") as log:
        code = subprocess.run(experiment_command(e, plan, channel_root, out_root, len(gpu_ids)), env=env, stdout=log, stderr=subprocess.STDOUT, cwd=CODE_ROOT).returncode
        status["train_exit"] = code
        if code == 0 and plan.get("regression"):
            reg = [sys.executable, str(TRAIN_DIR / "mmt_online_il_reg.py"), "--dp_run", str(run_dir), "--out_dir", str(run_dir / "reg")]
            for key, value in plan.get("regression_args", {}).items():
                reg += [f"--{key}", str(value)]
            status["reg_exit"] = subprocess.run(reg, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu_ids[0])}, stdout=log, stderr=subprocess.STDOUT, cwd=CODE_ROOT).returncode
    status["minutes"] = round((time.time() - t0) / 60, 1)
    return status


def schedule(experiments: list[dict], plan: dict, channel_root: Path, out_root: Path, gpu_ids: list[int]) -> list[dict]:
    k = int(plan.get("gpus_per_experiment", 1))
    if k < 1 or k > len(gpu_ids):
        raise ValueError(f"gpus_per_experiment={k} but {len(gpu_ids)} GPU(s) are available")
    slots = [gpu_ids[i * k:(i + 1) * k] for i in range(len(gpu_ids) // k)]
    pending, results, lock = queue.Queue(), [], threading.Lock()
    for e in experiments:
        pending.put(e)

    def worker(gpu_ids: list[int]) -> None:
        while True:
            try:
                e = pending.get_nowait()
            except queue.Empty:
                return
            print(f"[entry] start {e['name']} on GPU(s) {gpu_ids}", flush=True)
            status = run_experiment(e, plan, channel_root, out_root, gpu_ids)
            with lock:
                results.append(status)
                (out_root / "status.json").write_text(json.dumps(results, indent=1))
            print(f"[entry] done  {e['name']}: {status}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in slots]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results


def summarize(experiments: list[dict], statuses: list[dict], out_root: Path) -> list[dict]:
    by_name = {s["name"]: s for s in statuses}
    rows = []
    for e in experiments:
        run = out_root / e["name"]
        row = {**{k: v for k, v in e.items()}, "train_exit": by_name.get(e["name"], {}).get("train_exit"), "minutes": by_name.get(e["name"], {}).get("minutes")}
        log = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines()] if (run / "train_log.jsonl").exists() else []
        vals = [(r["val"]["pos_mm"], r["epoch"], r["val"]) for r in log if "val" in r]
        if vals:
            best = min(vals, key=lambda v: v[0])
            row.update(best_val_pos_mm=round(best[0], 3), best_epoch=best[1], best_val_rot_deg=round(best[2]["rot_deg"], 3), best_val_grip=round(best[2]["grip"], 4), final_loss=round(log[-1]["loss"], 5))
        reg = run / "reg" / "result.json"
        if reg.exists():
            row["reg_test_pos_mm"] = round(json.loads(reg.read_text())["test"]["pos_mm"], 3)
        rows.append(row)
    # best seed per setting (all keys except seed and name)
    setting_keys = {k for e in experiments for k in e} - GROUP_KEYS_EXCLUDED - {"name"}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(json.dumps({k: r.get(k) for k in sorted(setting_keys)}), []).append(r)
    for members in groups.values():
        scored = [m for m in members if "best_val_pos_mm" in m]
        for m in members:
            m["best_seed_of_setting"] = bool(scored) and m is min(scored, key=lambda x: x["best_val_pos_mm"])
    (out_root / "summary.json").write_text(json.dumps(rows, indent=1))
    fields = sorted({k for r in rows for k in r})
    with (out_root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(CODE_ROOT / "plan.json"))
    ap.add_argument("--channel_root", default=os.environ.get("IL_CHANNEL_ROOT", "/opt/ml/input/data"))
    ap.add_argument("--out_root", default=os.environ.get("IL_OUT_ROOT", "/opt/ml/checkpoints"))
    ap.add_argument("--gpu_ids", help="comma-separated CUDA device ids to use (default: all visible GPUs); repeat an id to run two experiments on one GPU in a test")
    ap.add_argument("--dry_run", action="store_true", help="print the experiments and their commands only")
    args = ap.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    experiments = expand_plan(plan)
    channel_root, out_root = Path(args.channel_root), Path(args.out_root)
    if args.gpu_ids:
        gpu_ids = [int(i) for i in args.gpu_ids.split(",")]
    else:
        import torch
        gpu_ids = list(range(torch.cuda.device_count()))
    n_gpus = len(gpu_ids)
    k = int(plan.get("gpus_per_experiment", 1))
    print(f"[entry] plan {plan.get('name')}: {len(experiments)} experiments, {n_gpus} GPU(s), {k} per experiment, {max(n_gpus // max(k, 1), 1)} at a time", flush=True)
    if args.dry_run:
        for e in experiments:
            print(e["name"], "\n   ", " ".join(experiment_command(e, plan, channel_root, out_root, k)))
        return 0
    out_root.mkdir(parents=True, exist_ok=True)
    for extra in (CODE_ROOT / "git_diff.txt", Path(args.plan)):                      # keep the code version and the plan next to the results
        if extra.exists():
            (out_root / extra.name).write_text(extra.read_text())
    statuses = schedule(experiments, plan, channel_root, out_root, gpu_ids)
    rows = summarize(experiments, statuses, out_root)
    for r in rows:
        print("[entry]", {k: r.get(k) for k in ("name", "train_exit", "minutes", "best_val_pos_mm", "best_epoch", "reg_test_pos_mm", "best_seed_of_setting")})
    return 0 if all(s.get("train_exit") == 0 and s.get("reg_exit", 0) == 0 for s in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
