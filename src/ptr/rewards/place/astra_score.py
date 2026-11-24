#!/usr/bin/env python3
"""Metrics for an astra_judge.py run, with the same definitions as plot_metric_tables.py.

Per episode the judged window ``[a, b]`` (ticks, 5 Hz) is scored against ground truth
``g = mean(hole_A, hole_B)``; positive = ``g >= 1``; predicted positive = ``P >= THRESHOLD`` with
``P = mean(pA, pB)`` and engaged yes/uncertain/no = 1 / 0.5 / 0, so an "uncertain" never counts as
positive. With ``--stride > 1`` each judgment is held until the next judged tick (what a slower
causal reward would do), so FP/FN/lag are counted over every tick of the window; lag therefore
has a resolution of the stride. A reply that did not parse (or an API error) counts as P = 0.

Block runs (astra_judge.py --block 5) give two rows: "as asked" = every tick's own answer, and
"online" = only each block's LAST tick, held until the next block ends. A block is answered after all
its ticks are seen, so "as asked" is optimistic (T1 was judged with T2..T5 in view) and is not what a
causal reward could do; "online" is.

Extra for a VLM (no numeric confidence exists): abstain rate (share of hole calls "uncertain"),
and the ground truth behind each answer -- "yes" precision, "no" correctness, and how often an
"uncertain" hole was in fact engaged.

Usage (from the repo root):
    .venv/bin/python3 -m src.ptr.rewards.place.astra_score data/astra_runs/send_... [more run dirs]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.ptr.rewards.place.plot_metric_tables import STEADY, THRESHOLD


def hold(ticks: np.ndarray, p: np.ndarray, a: int, b: int) -> np.ndarray:
    """Per-tick value over a..b: the latest judged tick's value (NaN -> 0 = no positive call)."""
    p = np.nan_to_num(p, nan=0.0)
    idx = np.searchsorted(ticks, np.arange(a, b + 1), side="right") - 1
    return p[np.clip(idx, 0, len(p) - 1)]


def score_run(run: Path, online: bool = False) -> dict:
    m = dict(n=0, ok=0, fp=0, fn=0, on=[], on_miss=0, off=[], off_miss=0, flips=0, steady=0,
             calls=0, uncertain=0, yes=[0, 0], no=[0, 0], unc_engaged=0, lat=[], bad=0, req=0,
             tok_in=0, tok_out=0)
    for f in sorted((run / "scores").glob("*.npz")):
        d = np.load(f)
        a, b = (int(x) for x in d["window"])
        ticks = d["tick"]
        last = d["last"] if "last" in d.files else np.ones(len(ticks), bool)
        use = last if online else np.ones(len(ticks), bool)
        pA, pB = hold(ticks[use], d["pA"][use], a, b), hold(ticks[use], d["pB"][use], a, b)
        p = (pA + pB) / 2
        gA, gB = d["gtA"].astype(float), d["gtB"].astype(float)
        g = (gA + gB) / 2
        y, pos, n = g >= 1, p >= THRESHOLD, len(g)
        steady = np.array([STEADY <= i < n - STEADY
                           and bool((g[i - STEADY:i + STEADY + 1] == g[i]).all()) for i in range(n)])
        m["n"] += n
        m["ok"] += int((pos == y).sum())
        m["fp"] += int((pos & ~y).sum())
        m["fn"] += int((~pos & y).sum())
        for i in range(1, n):
            if y[i] and not y[i - 1]:
                w = np.where(pos[i:])[0]
                m["on"].append(int(w[0])) if len(w) else m.__setitem__("on_miss", m["on_miss"] + 1)
            if y[i - 1] and not y[i]:
                w = np.where(~pos[i:])[0]
                m["off"].append(int(w[0])) if len(w) else m.__setitem__("off_miss", m["off_miss"] + 1)
            if steady[i] and steady[i - 1]:
                m["steady"] += 1
                m["flips"] += int(pos[i] != pos[i - 1])
        # per call (judged ticks only): what was the truth behind each answer
        sel = ticks - a
        for pv, gt in ((d["pA"], gA[sel]), (d["pB"], gB[sel])):
            for v, t in zip(pv, gt):
                m["calls"] += 1
                if np.isnan(v):
                    m["bad"] += 1
                elif v == 0.5:
                    m["uncertain"] += 1
                    m["unc_engaged"] += int(t == 1)
                elif v == 1.0:
                    m["yes"][0] += int(t == 1); m["yes"][1] += 1
                else:
                    m["no"][0] += int(t == 0); m["no"][1] += 1
    log = run / "responses.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            m["req"] += 1
            m["lat"].append(r["latency_s"])
            u = r.get("usage") or {}
            m["tok_in"] += u.get("input_tokens") or 0
            m["tok_out"] += u.get("output_tokens") or 0
    return m


def _mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def row(name: str, m: dict) -> str:
    n = max(m["n"], 1)
    on_n = len(m["on"]) + m["on_miss"]
    off_n = len(m["off"]) + m["off_miss"]
    return (f"| {name} | {m['n']} | {100 * m['ok'] / n:.1f}% | {m['fp']} | {m['fn']} "
            f"| {_mean(m['on']):.1f} ({m['on_miss']}/{on_n} missed) | {_mean(m['off']):.1f} ({m['off_miss']}/{off_n} missed) "
            f"| {m['flips']}/{m['steady']} "
            f"| {100 * m['uncertain'] / max(m['calls'], 1):.0f}% | {100 * m['bad'] / max(m['calls'], 1):.0f}% "
            f"| {m['yes'][0]}/{m['yes'][1]} | {m['no'][0]}/{m['no'][1]} | {m['unc_engaged']}/{m['uncertain']} "
            f"| {_mean(m['lat']):.1f} | {m['tok_in'] / 1e3:.0f}k / {m['tok_out'] / 1e3:.0f}k |")


HEADER = ("| run | ticks | accuracy | FP ticks | FN ticks | onset lag (ticks) | offset lag (ticks) | flips (steady) "
          "| abstain | unparsed | yes correct | no correct | 'uncertain' was engaged | latency s | tokens in / out |\n"
          "|" + "---|" * 15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="astra_judge.py --send output dirs")
    ap.add_argument("--write", action="store_true", help="also save each run's table as <run>/metrics.md")
    args = ap.parse_args()
    head = f"threshold {THRESHOLD}; 1 tick = 0.2 s; lag in ticks\n\n{HEADER}"
    print(head)
    for r in args.runs:
        run = Path(r)
        blocky = any(("last" in np.load(f).files and not np.load(f)["last"].all()) for f in (run / "scores").glob("*.npz"))
        rows = [row(run.name + (" (as asked)" if blocky else ""), score_run(run))]
        if blocky:
            rows.append(row(run.name + " (online)", score_run(run, online=True)))
        print("\n".join(rows))
        if args.write:
            (run / "metrics.md").write_text(head + "\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
