#!/usr/bin/env python3
"""Astra (VLM) per-hole insertion judge -- an OFFLINE baseline for the reward experiments, fed the
same per-tick inputs as the vision+F/T GRU (see astra_inputs.py): the three ROI crops and/or ONE
plot of the last 5 ticks of wrench / pose / twist. Stateless (one request per tick, no memory).

Block mode (--block N, e.g. 5): ONE request per non-overlapping block of N ticks (inputs of all N
ticks, N answers back; ``--stride`` is then ignored). Blocks are NOT causal: the answer for T1 is
written after seeing T2..T5 (the prompt asks for earlier-ticks-only, which cannot be enforced), so
astra_score.py reports an "online" view too (each block's last tick, held until the next block).

Modalities (--modality): ``vision`` (crops), ``ft`` (plot), ``vision_ft`` (both).
Few-shot (--shots K): K labeled examples per state (pre-contact, A only, B only, both, removed)
from the TRAINING episodes (--train-episodes) go in front of every query; 0 = zero-shot.
The prompt is astra_prompt.md (per-task camera notes at its end).

Scores are written per episode as ``scores/<episode>.npz`` (tick, pA, pB, window ground truth) plus
``responses.jsonl`` (raw reply, parsed JSON incl. evidence text, latency); astra_score.py turns them
into the same metrics as plot_metric_tables.py (accuracy, FP, FN, onset/offset lag) + abstain rate.
engaged yes/uncertain/no -> 1 / 0.5 / 0; the model gives no numeric confidence.

SAFETY: this sends robot-cell camera images and force/pose plots to an EXTERNAL service. By default
the script is a DRY RUN: it builds every request, reports how many images/MB would go out, writes
one example payload (images replaced by sizes) and sends nothing. Sending needs ``--send`` AND
``--i-have-infosec-approval`` (TRI Information Security owns that decision -- the flag only makes the
gate explicit) AND either ``OPENAI_API_KEY`` or ``--backend bedrock`` (AWS SSO: ``aws sso login --profile mmt-yan``;
Converse API, JPEG bytes). A run that would exceed ``--max-images`` is refused, not cut.

Requests are built in the OpenAI Responses format and converted for Bedrock (to_converse). No
temperature is set (not known whether the model accepts one).

Usage (from the repo root; --window clip scores each episode's contact-trimmed clip range):
    .venv/bin/python3 -m src.ptr.rewards.place.astra_judge --task place_large_cam \\
        --modality vision_ft --stride 2 --shots 1 \\
        --episodes "data/place_large_cam/episodes/evaluation_teleop_training2/raw/episode_*.npz" \\
        --train-episodes "data/place_large_cam/episodes/training2/raw/episode_*.npz"
    #   5-tick blocks (one request per 5 ticks, 5 answers each): add  --block 5
    # real run only after approval: add  --send --i-have-infosec-approval  (OPENAI_API_KEY set)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.place.astra_inputs import (
    HORIZON, load_signals, render_horizon_plot, task_config)
from src.ptr.rewards.place.classifier_common import timestamp
from src.ptr.rewards.place.image_head import _TASK_CONFIGS

DEFAULT_MODEL = "gpt-6-astra"   # OpenAI API id (confirmed by the user)
BEDROCK_MODEL = "us.openai.gpt-6-astra"   # Bedrock US inference profile (no on-demand id)
PROMPT_FILE = Path(__file__).with_name("astra_prompt.md")
MODALITIES = ("vision", "ft", "vision_ft")
CAM_LABELS = {"rgb": "HEAD", "rgb_left_wrist": "LEFT_WRIST", "rgb_right_wrist": "RIGHT_WRIST"}
SCORE = {"yes": 1.0, "uncertain": 0.5, "no": 0.0}

# few-shot states: (A, B) filled, with "00" split into before the first insertion / after removal
STATES = ("pre00", "10", "01", "11", "post00")
STATE_TRUTH = {
    "pre00": "Hole A engaged: no. Hole B engaged: no. (The part is approaching; no peg has entered yet.)",
    "10": "Hole A engaged: yes. Hole B engaged: no.",
    "01": "Hole A engaged: no. Hole B engaged: yes.",
    "11": "Hole A engaged: yes. Hole B engaged: yes.",
    "post00": "Hole A engaged: no. Hole B engaged: no. (The part was inserted earlier and has been lifted off.)",
}


# --- Prompt -------------------------------------------------------------------

def build_prompt(task: str, modality: str, block: int = 1, prompt_file: Path = PROMPT_FILE,
                 pose: bool = True) -> str:
    """Fill astra_prompt.md for a task and modality: keep/drop the tagged blocks, insert the camera notes."""
    text = prompt_file.read_text()
    body = re.split(r"^=== PROMPT ===\s*$", text, flags=re.M)[1].strip("\n")
    notes = dict(re.findall(r"=== VIEW_NOTES (\S+) ===\n(.*?)(?=\n=== |\Z)", text, re.S))
    if task not in notes:
        raise SystemExit(f"{prompt_file.name} has no 'VIEW_NOTES {task}' block (have {sorted(notes)})")
    keep = {"VISION": "vision" in modality, "FT": "ft" in modality, "BOTH": modality == "vision_ft",
            "VISION_ONLY": modality == "vision", "FT_ONLY": modality == "ft",
            "SINGLE": block == 1, "BLOCK": block > 1, "POSE": pose, "NOPOSE": not pose}
    pat = re.compile(r"\[(VISION_ONLY|FT_ONLY|VISION|FT|BOTH|SINGLE|BLOCK|POSE|NOPOSE)\](.*?)\[/\1\]", re.S)
    while True:   # tags nest (e.g. a modality tag inside [BLOCK]); resolve until none are left
        new = pat.sub(lambda m: m.group(2) if keep[m.group(1)] else "", body)
        if new == body:
            break
        body = new
    body = body.replace("{{VIEW_NOTES}}", notes[task].strip())
    return re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


# --- Images -------------------------------------------------------------------

def encode_jpeg(frame: np.ndarray, roi: Optional[tuple] = None, max_side: int = 768,
                quality: int = 90) -> bytes:
    """RGB uint8 frame -> JPEG bytes (optional ROI crop, longest side <= max_side)."""
    if roi is not None:
        x0, y0, x1, y1 = roi
        frame = frame[y0:y1, x0:x1]
    h, w = frame.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def crop_jpegs(path: Path, rois: dict, ticks: list[int], max_side: int) -> dict:
    """{tick: [(camera label, jpeg)]} for the ROI crops; one camera array in memory at a time."""
    data = np.load(path, allow_pickle=True)
    out = {t: [] for t in ticks}
    for cam, label in CAM_LABELS.items():
        if cam not in rois:
            continue
        arr = data[cam]
        for t in ticks:
            out[t].append((label, encode_jpeg(arr[t], rois[cam], max_side)))
        del arr
    return out


def tick_images(modality: str, crops: dict, sig: dict, t: int, plot_max_side: int, pose: bool = True) -> list:
    imgs = list(crops[t]) if "vision" in modality else []
    if "ft" in modality:
        imgs.append(("PLOT", encode_jpeg(render_horizon_plot(sig, t, pose=pose), None, plot_max_side)))
    return imgs


def block_images(modality: str, crops: dict, sig: dict, ticks: list[int], plot_max_side: int,
                 pose: bool = True) -> list:
    """Images of a block of ticks: every tick's crops labeled "T<k> <camera>", then ONE plot ending at
    the last tick (its 5-tick horizon is the block itself when the block has 5 ticks)."""
    imgs = []
    if "vision" in modality:
        for k, t in enumerate(ticks, 1):
            imgs += [(f"T{k} {label}", jpg) for label, jpg in crops[t]]
    if "ft" in modality:
        imgs.append((f"PLOT (T1..T{len(ticks)})",
                     encode_jpeg(render_horizon_plot(sig, ticks[-1], pose=pose), None, plot_max_side)))
    return imgs


# --- Episodes, windows, few-shot ------------------------------------------------

def read_holes(raw: Path) -> np.ndarray:
    return np.load(raw.parent / f"holes_{raw.stem}.npz")["hole_filled"].astype(int)


def clip_window(raw: Path) -> Optional[tuple[int, int]]:
    """Raw-tick range of the episode's contact-trimmed clips (same range plot_metric_tables.py scores)."""
    clips = sorted((raw.parent.parent / "dataset").glob(f"{raw.stem}_seg*_clean_contact.npz"))
    if not clips:
        return None
    ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
    idx = {int(t): i for i, t in enumerate(ts)}
    ii = [idx[int(t)] for c in clips for t in np.load(c, allow_pickle=True)["timestamp"].reshape(-1)]
    return min(ii), max(ii)


def tick_states(holes: np.ndarray) -> list[str]:
    seen, out = False, []
    for a, b in holes:
        seen = seen or bool(a or b)
        out.append(f"{a}{b}" if (a or b) else ("post00" if seen else "pre00"))
    return out


def pick_examples(train_raw: list[Path], per_state: int, margin: int = 3, seed: int = 0) -> list[dict]:
    """Deterministic few-shot picks: per state, the middle tick of the longest constant run of each
    training episode (runs shorter than 2*margin+1 skipped, so no example sits on a label change),
    longest runs first, one per episode; then shuffled so the state order carries no hint."""
    picks = []
    for state in STATES:
        cands = []
        for path in train_raw:
            holes = read_holes(path)
            a, b = clip_window(path) or (0, len(holes) - 1)
            st = tick_states(holes)
            t, best = a, None
            while t <= b:
                u = t
                while u + 1 <= b and st[u + 1] == st[t]:
                    u += 1
                if st[t] == state and u - t + 1 >= 2 * margin + 1 and (best is None or u - t > best[1] - best[0]):
                    best = (t, u)
                t = u + 1
            if best:
                cands.append({"path": path, "tick": (best[0] + best[1]) // 2, "state": state,
                              "run": best[1] - best[0] + 1})
        cands.sort(key=lambda c: (-c["run"], str(c["path"])))
        if len(cands) < per_state:
            print(f"WARNING: only {len(cands)} training episode(s) have state {state!r} "
                  f"(wanted {per_state})")
        picks += cands[:per_state]
    random.Random(seed).shuffle(picks)
    return picks


def build_examples(picks: list[dict], task: str, modality: str, crop_max_side: int,
                   plot_max_side: int, block: int = 1, pose: bool = True) -> list[dict]:
    """Labeled examples; with block > 1 each example is a block of ``block`` ticks centered on the
    picked tick (inside a constant-label run, so the one truth holds for every tick)."""
    rois, target = task_config(task)
    out = []
    for p in picks:
        t0 = p["tick"] - block // 2
        ticks = list(range(t0, t0 + block))
        crops = crop_jpegs(p["path"], rois, ticks, crop_max_side) if "vision" in modality else {t: [] for t in ticks}
        sig = load_signals(p["path"], target) if "ft" in modality else None
        imgs = (tick_images(modality, crops, sig, ticks[0], plot_max_side, pose) if block == 1
                else block_images(modality, crops, sig, ticks, plot_max_side, pose))
        truth = STATE_TRUTH[p["state"]] + (f" (the same for all {block} ticks)" if block > 1 else "")
        out.append({"truth": truth, "state": p["state"], "source": f"{p['path'].name}@{p['tick']}", "images": imgs})
    return out


# --- Request / reply ------------------------------------------------------------

def _img_part(label: str, jpg: bytes) -> list[dict]:
    return [{"type": "input_text", "text": label},
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}]


def build_request(model: str, prompt: str, examples: list[dict], sample_id: str, images: list,
                  block: int = 1) -> dict:
    """OpenAI Responses-API request: one user turn = prompt, [labeled examples], then the query."""
    content: list[dict] = [{"type": "input_text", "text": prompt}]
    if examples:
        content.append({"type": "input_text", "text":
                        "LABELED EXAMPLES. The labels are human ground truth for these examples only. "
                        "The query after them is NOT labeled and can be in any state."})
        for k, ex in enumerate(examples, 1):
            what = "Ground truth" if block == 1 else f"Ground truth for the {block} ticks T1..T{block}"
            content.append({"type": "input_text", "text": f"EXAMPLE {k}. {what}: {ex['truth']}"})
            for label, jpg in ex["images"]:
                content += _img_part(label, jpg)
    ticks_txt = "" if block == 1 else f" The {block} consecutive ticks T1..T{block} follow."
    content.append({"type": "input_text", "text": f"QUERY sample_id={sample_id}.{ticks_txt} Return the JSON for this query only."})
    for label, jpg in images:
        content += _img_part(label, jpg)
    return {"model": model, "input": [{"role": "user", "content": content}]}


def parse_reply(text: str, block: int = 1) -> Optional[dict]:
    """Reply -> {"pA": [..], "pB": [..], "json": d} with one score per tick of the block; None if it
    is not the expected JSON (code fences/prose tolerated) or has the wrong number of ticks."""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(text[i:j + 1])
        if block == 1:
            pa = [SCORE[str(d["hole_A"]["engaged"]).strip().lower()]]
            pb = [SCORE[str(d["hole_B"]["engaged"]).strip().lower()]]
        else:
            if len(d["ticks"]) != block:
                return None
            pa = [SCORE[str(t["hole_A"]).strip().lower()] for t in d["ticks"]]
            pb = [SCORE[str(t["hole_B"]).strip().lower()] for t in d["ticks"]]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None
    return {"pA": pa, "pB": pb, "json": d}


def to_converse(request: dict) -> list[dict]:
    """The request's user turn as Bedrock Converse content blocks (JPEG bytes, not base64)."""
    out = []
    for part in request["input"][0]["content"]:
        if part["type"] == "input_text":
            out.append({"text": part["text"]})
        else:
            out.append({"image": {"format": "jpeg", "source": {
                "bytes": base64.b64decode(part["image_url"].split(",", 1)[1])}}})
    return out


_BEDROCK: dict = {}


def send_request(request: dict, backend: str = "openai", profile: Optional[str] = None,
                 region: Optional[str] = None, max_tokens: int = 4000) -> tuple[str, Optional[dict]]:
    """Call the API; return (reply text, token usage dict or None). SDKs are imported lazily so dry
    runs need none: ``openai`` (not in pyproject yet) or ``boto3`` (Bedrock Converse API)."""
    if backend == "bedrock":
        if "client" not in _BEDROCK:
            import boto3   # noqa: PLC0415
            from botocore.config import Config   # noqa: PLC0415
            _BEDROCK["client"] = boto3.Session(profile_name=profile, region_name=region).client(
                "bedrock-runtime", config=Config(retries={"max_attempts": 5, "mode": "adaptive"},
                                                 read_timeout=300))
        resp = _BEDROCK["client"].converse(
            modelId=request["model"], messages=[{"role": "user", "content": to_converse(request)}],
            inferenceConfig={"maxTokens": max_tokens})
        text = "".join(b.get("text", "") for b in resp["output"]["message"]["content"])
        u = resp.get("usage") or {}
        return text, {"input_tokens": u.get("inputTokens"), "output_tokens": u.get("outputTokens"),
                      "stop_reason": resp.get("stopReason")}
    from openai import OpenAI   # noqa: PLC0415
    resp = OpenAI().responses.create(**request)
    u = getattr(resp, "usage", None)
    return resp.output_text, (u.model_dump() if hasattr(u, "model_dump") else None)


def redact(request: dict) -> dict:
    ex = json.loads(json.dumps(request))
    for part in ex["input"][0]["content"]:
        if part["type"] == "input_image":
            part["image_url"] = f"<jpeg data-uri, {len(part['image_url'])} chars>"
    return ex


# --- Main -----------------------------------------------------------------------

def sample_ticks(a: int, b: int, stride: int) -> list[int]:
    return sorted(set(range(a, b + 1, stride)) | {a, b})


def make_blocks(a: int, b: int, n: int) -> list[list[int]]:
    """Non-overlapping blocks of n ticks tiling a..b; the last one is shifted back to a full n ticks
    (so its first ticks repeat the previous block's -- the later block's answers win in scoring)."""
    out = []
    for s0 in range(a, b + 1, n):
        s0 = min(s0, max(0, b - n + 1))
        out.append(list(range(s0, s0 + n)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(set(_TASK_CONFIGS) & {"place_large_cam", "place_middle_cam"}))
    ap.add_argument("--modality", required=True, choices=MODALITIES)
    ap.add_argument("--episodes", nargs="+", required=True, help="RAW episode npz globs to judge")
    ap.add_argument("--train-episodes", nargs="*", default=[], help="RAW training episode globs (few-shot pool)")
    ap.add_argument("--shots", type=int, default=0, help="examples per state (5 states); 0 = zero-shot")
    ap.add_argument("--block", type=int, default=1, help="ticks judged per request (1 = one tick per request)")
    ap.add_argument("--stride", type=int, default=1, help="block 1 only: judge every Nth tick (+ window ends)")
    ap.add_argument("--window", choices=("clip", "all"), default="clip")
    ap.add_argument("--max-images", type=int, default=2000, help="refuse a run that would send more images")
    ap.add_argument("--backend", choices=("openai", "bedrock"), default="openai")
    ap.add_argument("--model", default=None, help=f"default: {DEFAULT_MODEL} (openai) / {BEDROCK_MODEL} (bedrock)")
    ap.add_argument("--aws-profile", default="mmt-yan", help="bedrock only")
    ap.add_argument("--aws-region", default="us-west-2", help="bedrock only")
    ap.add_argument("--max-output-tokens", type=int, default=4000, help="bedrock only")
    ap.add_argument("--prompt-file", default=str(PROMPT_FILE))
    ap.add_argument("--crop-max-side", type=int, default=768)
    ap.add_argument("--plot-max-side", type=int, default=1400)
    ap.add_argument("--no-pose", action="store_true",
                    help="plot has force/torque + twist only (no pose panels); recorded in config.json")
    ap.add_argument("--workers", type=int, default=1, help="parallel requests (bedrock rate limits unknown)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--send", action="store_true", help="actually call the API (default: dry run)")
    ap.add_argument("--i-have-infosec-approval", action="store_true")
    args = ap.parse_args()

    if args.send and not args.i_have_infosec_approval:
        raise SystemExit("--send needs --i-have-infosec-approval: robot-cell images leave TRI. "
                         "Ask TRI Information Security first.")
    if args.send and args.backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("--send needs OPENAI_API_KEY in the environment (or use --backend bedrock)")
    args.model = args.model or (BEDROCK_MODEL if args.backend == "bedrock" else DEFAULT_MODEL)
    if args.shots and not args.train_episodes:
        raise SystemExit("--shots needs --train-episodes")
    if args.block != 1 and args.block != HORIZON:
        raise SystemExit(f"--block must be 1 or {HORIZON} (the plot's horizon); got {args.block}")

    raws = sorted({Path(p) for pat in args.episodes for p in glob(pat)
                   if re.fullmatch(r"episode_\d+\.npz", Path(p).name)})
    train = sorted({Path(p) for pat in args.train_episodes for p in glob(pat)
                    if re.fullmatch(r"episode_\d+\.npz", Path(p).name)})
    if not raws:
        raise SystemExit(f"no episodes match {args.episodes}")
    if set(raws) & set(train):
        raise SystemExit("an episode is in both --episodes and --train-episodes")
    pose = not args.no_pose
    prompt = build_prompt(args.task, args.modality, args.block, Path(args.prompt_file), pose)
    rois, target = task_config(args.task)
    out_dir = Path(args.output_dir or _REPO_ROOT / "data" / "astra_runs"
                   / f"{'send' if args.send else 'dry'}_{args.task}_{args.modality}_s{args.shots}_b{args.block}_{timestamp()}")
    (out_dir / "scores").mkdir(parents=True, exist_ok=True)

    examples = []
    if args.shots:
        picks = pick_examples(train, args.shots, margin=max(3, args.block // 2 + 1), seed=args.seed)
        examples = build_examples(picks, args.task, args.modality, args.crop_max_side, args.plot_max_side, args.block, pose)
        print(f"few-shot: {len(examples)} examples:", [e["source"] + ":" + e["state"] for e in examples])
    ex_images = sum(len(e["images"]) for e in examples)

    # plan: every episode's groups of ticks (one request each), so the image count is known up front
    plan = []
    for raw in raws:
        n = len(read_holes(raw))
        win = clip_window(raw) if args.window == "clip" else (0, n - 1)
        if win is None:
            print(f"skip {raw.name}: no clip in {raw.parent.parent / 'dataset'} (use --window all to judge it)")
            continue
        a, b = win
        groups = ([[t] for t in sample_ticks(a, b, args.stride)] if args.block == 1
                  else make_blocks(a, b, args.block))
        plan.append((raw, a, b, groups))
    n_req = sum(len(p[3]) for p in plan)
    per_req = (len(rois) * args.block if "vision" in args.modality else 0) + (1 if "ft" in args.modality else 0)
    n_img = n_req * (per_req + ex_images)
    print(f"plan: {len(plan)} episodes, {n_req} requests ({args.block} tick(s) each), {per_req}+{ex_images} images "
          f"each (query + few-shot) = {n_img} images; prompt {len(prompt)} chars")
    if n_img > args.max_images:
        raise SystemExit(f"{n_img} images exceeds --max-images {args.max_images}; raise it or use fewer "
                         f"--shots / a larger --block. Nothing was sent.")

    rng = random.Random(args.seed)
    log = open(out_dir / "responses.jsonl", "w") if args.send else None
    total_bytes = sum(len(j) for e in examples for _, j in e["images"]) * n_req
    example_written = False
    for raw, a, b, groups in plan:
        holes = read_holes(raw)
        all_ticks = sorted({t for g in groups for t in g})
        crops = crop_jpegs(raw, rois, all_ticks, args.crop_max_side) if "vision" in args.modality else {t: [] for t in all_ticks}
        sig = load_signals(raw, target) if "ft" in args.modality else None
        res = {}   # tick -> (pA, pB, is the last tick of its block); a later block overwrites a repeated tick
        jobs = []   # (ticks, sample id, request) -- built first so the calls can run in parallel
        for g in groups:
            imgs = (tick_images(args.modality, crops, sig, g[0], args.plot_max_side, pose) if args.block == 1
                    else block_images(args.modality, crops, sig, g, args.plot_max_side, pose))
            total_bytes += sum(len(x) for _, x in imgs)
            sid = f"s{rng.randrange(16 ** 6):06x}"   # opaque: the id must not reveal episode order/tick
            req = build_request(args.model, prompt, examples, sid, imgs, args.block)
            if not args.send:
                if not example_written:
                    (out_dir / "example_request.json").write_text(json.dumps(redact(req), indent=1))
                    example_written = True
                continue
            jobs.append((g, sid, req))

        def call(job):
            t0, text, usage, err = time.time(), "", None, None
            try:
                text, usage = send_request(job[2], args.backend, args.aws_profile, args.aws_region,
                                           args.max_output_tokens)
            except Exception as e:   # noqa: BLE001 -- record and continue; scorer counts it
                err = f"{type(e).__name__}: {e}"
            return text, usage, err, round(time.time() - t0, 3)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for (g, sid, _), (text, usage, err, lat) in zip(jobs, pool.map(call, jobs)):
                parsed = parse_reply(text, args.block) if text else None
                for k, t in enumerate(g):
                    res[t] = (parsed["pA"][k] if parsed else np.nan, parsed["pB"][k] if parsed else np.nan, k == len(g) - 1)
                log.write(json.dumps({"episode": raw.stem, "ticks": g, "sample_id": sid, "raw": text,
                                      "parsed": parsed["json"] if parsed else None, "error": err, "usage": usage,
                                      "latency_s": lat}) + "\n")
                log.flush()
        if args.send:
            ts = np.array(sorted(res))
            np.savez(out_dir / "scores" / f"{raw.stem}.npz", tick=ts, pA=np.array([res[t][0] for t in ts]),
                     pB=np.array([res[t][1] for t in ts]), last=np.array([res[t][2] for t in ts]),
                     window=np.array([a, b]), gtA=holes[a:b + 1, 0], gtB=holes[a:b + 1, 1])
        print(f"{raw.name}: window {a}..{b}, {len(groups)} requests ({'scored' if args.send else 'dry run'})")

    (out_dir / "config.json").write_text(json.dumps(
        {**{k: v for k, v in vars(args).items()}, "n_requests": n_req, "n_images": n_img,
         "image_mb": round(total_bytes / 1e6, 1), "prompt": prompt,
         "examples": [{"truth": e["truth"], "source": e["source"]} for e in examples]}, indent=1, default=str))
    print(f"\n{'SENT' if args.send else 'DRY RUN - nothing sent'}: {n_req} requests, {n_img} images, "
          f"~{total_bytes / 1e6:.0f} MB of JPEG -> {out_dir}")
    if not args.send:
        print("example payload:", out_dir / "example_request.json")


if __name__ == "__main__":
    main()
