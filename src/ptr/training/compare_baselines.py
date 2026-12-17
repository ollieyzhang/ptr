#!/usr/bin/env python3
"""
Merge the logs of the three methods run from the SAME init-config file into one per-start table:
  * the PTR state machine   (training/mmt_heuristic_baseline.py  -> <dir>/episodes.csv)
  * the bang-bang baseline  (training/mmt_bang_bang_baseline.py   -> <dir>/episodes.csv)
  * the online-RL policy    (training/mmt_online_rl_eval.py --init_configs ... -> onlinerl_eval_*.csv)

Every method uses the same starts (row i of the init-config file), the same success rule (the
env's success classifier above its threshold for its window = ``terminated``) and the same
trajectory length (the env's max_traj_length, 100 steps = 20 s at 5 Hz). Steps are control steps
(5 Hz); "time" = steps / --control_hz.

Usage (any subset of the three inputs):
    uv run python src/ptr/training/compare_baselines.py \\
        --init_configs src/ptr/baselines/configs/place_small_init_seed0.json \\
        --state_machine src/ptr/training/baseline_outputs/heuristic_small_seed0 \\
        --bang_bang src/ptr/training/baseline_outputs/bangbang_small_seed0 \\
        --policy_csv <checkpoint dir>/onlinerl_eval_place_small_<time>.csv \\
        --out comparison_small_seed0.csv

Rows are matched by the init-config row index; the policy eval CSV is read with the start_episode
stored in its .meta.json (episode e of that run = row start_episode + e).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.utils.heuristic_init_configs import load_init_configs


def read_episodes_csv(folder: Path) -> dict[int, tuple[bool, int | None, int]]:
    """{init row: (success, success_step or None, n_ticks)} from a baseline driver's episodes.csv."""
    out = {}
    with open(Path(folder) / "episodes.csv", newline="") as f:
        for r in csv.DictReader(f):
            step = r["success_step"]
            out[int(r["init_row"])] = (r["success"] == "True", int(step) if step != "" else None,
                                       int(r["n_ticks"]))
    return out


def read_policy_csv(path: Path) -> dict[int, tuple[bool, int | None, int]]:
    """{init row: (success, success_step or None, n_steps)} from an eval CSV (episode, step, ..., terminated)."""
    path = Path(path)
    meta_path = path.with_suffix(".meta.json")
    start = 0
    if meta_path.exists():
        start = int(json.loads(meta_path.read_text()).get("start_episode", 0) or 0)
    eps: dict[int, list[dict]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            eps.setdefault(int(r["episode"]), []).append(r)
    out = {}
    for e, rows in eps.items():
        term = [i for i, r in enumerate(rows) if r["terminated"] == "True"]
        out[start + e] = (bool(term), term[0] if term else None, len(rows))
    return out


def summarize(name: str, res: dict, rows: list[int], hz: float) -> list[str]:
    done = [res[r] for r in rows if r in res]
    if not done:
        return [f"{name:14s} no episodes"]
    n_ok = sum(d[0] for d in done)
    steps = [d[1] + 1 for d in done if d[0]]   # steps taken to the success tick (1-based)
    t = f"{np.mean(steps) / hz:5.1f} s (median {np.median(steps) / hz:.1f} s)" if steps else "n/a"
    return [f"{name:14s} {n_ok:3d}/{len(done):<3d} = {100 * n_ok / len(done):3.0f}%   time to success, mean {t}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init_configs", required=True)
    ap.add_argument("--state_machine", help="output folder of mmt_heuristic_baseline.py")
    ap.add_argument("--bang_bang", help="output folder of mmt_bang_bang_baseline.py")
    ap.add_argument("--policy_csv", help="onlinerl_eval_*.csv of the RL policy run with --init_configs")
    ap.add_argument("--control_hz", type=float, default=5.0)
    ap.add_argument("--out", help="write the per-start table as CSV")
    args = ap.parse_args()

    cfg = load_init_configs(args.init_configs)
    methods = {}
    if args.state_machine:
        methods["state machine"] = read_episodes_csv(Path(args.state_machine))
    if args.bang_bang:
        methods["bang-bang"] = read_episodes_csv(Path(args.bang_bang))
    if args.policy_csv:
        methods["RL policy"] = read_policy_csv(Path(args.policy_csv))
    if not methods:
        raise SystemExit("give at least one of --state_machine, --bang_bang, --policy_csv")

    rows = sorted(set().union(*[set(m) for m in methods.values()]))
    header = ["row", "bias_x_cm", "bias_y_cm", "bias_yaw_deg"] + [
        f"{n}_{k}" for n in methods for k in ("success", "steps_to_success")]
    table = []
    for r in rows:
        b = cfg.bias(r)
        line = [r, f"{100 * b[0]:+.2f}", f"{100 * b[1]:+.2f}", f"{np.degrees(b[5]):+.1f}"]
        for m in methods.values():
            if r in m:
                ok_, step, _ = m[r]
                line += ["yes" if ok_ else "no", "" if step is None else step + 1]
            else:
                line += ["", ""]
        table.append(line)

    widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for line in table:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, widths)))
    print("\nSummary (same starts, same classifier success rule, same fixed trajectory length):")
    common = [r for r in rows if all(r in m for m in methods.values())]
    for name, m in methods.items():
        for s in summarize(name, m, rows, args.control_hz):
            print("  " + s)
    if len(methods) > 1:
        print(f"  ({len(common)} starts have all {len(methods)} methods; the success rates above use every start each method ran)")
    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(table)
        print(f"table -> {args.out}")


if __name__ == "__main__":
    main()
