#!/usr/bin/env python3
"""Inventory of the reward models of place_large_cam / place_middle_cam.

Source of truth: ``data/<object>/models.json`` (hand-edited: for each model folder its tier, an optional role name and a note). This tool scans the model folders of the object,
joins what it finds with the registry and renders ``data/<object>/MODELS.md``; models that are not in the registry are listed as "unassigned". With ``--apply`` it also creates the
role links ``data/<object>/models/<role>`` -> the model folder (relative symlinks) for every deployed / reference entry. Nothing is ever moved, copied or deleted: model folders stay
where they are, so the absolute paths in configs and scoring scripts keep working. Default (no --apply) is a dry run that only prints a summary.

Release note: the models shipped in the release live in data/success_classifier/<task>/ and data/contact_encoder/<task>/ (flat folders, see the README.txt in each);
this tool only scans the training layout below, which is not part of the release.

Where it looks (per object):
    data/<object>/runs*/...                                   the per-object run folders  (registry path relative to data/<object>/)
    data/vision_color_cue/{deploy,deploy_resnet,vision_only,fused_frozen_attn}/.../<object>   the SigLIP2 / ResNet18 attention models
    data/vision_color_cue/vision_only_variants/*              (large hole A experiments)
    data/vision_color_cue/runs, data/pooled_large_middle_ft/runs/...   shared by both objects
  Folders outside data/<object>/ are written in the registry with a leading "@" and are relative to data/ (e.g. "@vision_color_cue/deploy/large").

Tiers:
    deployed   the model the online RL reward uses
    reference  kept: baselines for the robustness tables / one model per modality
    archive    superseded or incomplete; kept on disk, not used
    scratch    experiments that can be deleted once you agree
    (unassigned = scanned but not in models.json yet)

Usage (repo root):  python src/ptr/rewards/place/list_reward_models.py [--apply] [--object place_large_cam] [--list-unassigned]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "data"
OBJECTS = ("place_large_cam", "place_middle_cam")
SHORT = {"place_large_cam": "large", "place_middle_cam": "middle"}
TIERS = ("deployed", "reference", "archive", "scratch")
CAM = {"rgb": "head", "rgb_left_wrist": "left wrist", "rgb_right_wrist": "right wrist"}
KINDS = [("stateful_gru_wrench_enc", "F/T GRU"), ("vision_ft_gru", "vision (+F/T) GRU"), ("image_head", "vision MLP"), ("image_tcn", "vision TCN"),
         ("pose_gru", "pose GRU"), ("contact_state_tcn", "contact TCN"), ("final_resnet18", "vision MLP"), ("cv_", "cross-validation")]
VC = DATA / "vision_color_cue"
# external model folders: (folder under vision_color_cue, family, encoder from the path?)
EXTERNAL = {"deploy": ("vision + F/T, joint", "SigLIP2"), "deploy_resnet": ("vision + F/T, joint", "ResNet18"), "vision_only": ("vision-only", None),
            "fused_frozen_attn": ("vision + F/T, frozen vision-only attention", None), "vision_only_variants": ("vision-only variant (large hole A)", "ResNet18")}
HOLE_CAMS = {"large": "A left wrist, B head", "middle": "A left wrist, B right wrist"}


def kind_of(name: str) -> str:
    for prefix, kind in KINDS:
        if name.startswith(prefix):
            return kind
    return "other"


def key_of(folder: Path, obj_root: Path) -> str:
    """Registry key: path relative to data/<object>/ for the object's own folders, '@' + path relative to data/ otherwise."""
    try:
        return str(folder.relative_to(obj_root))
    except ValueError:
        return "@" + str(folder.relative_to(DATA))


def real_path(key: str, obj_root: Path) -> Path:
    return DATA / key[1:] if key.startswith("@") else obj_root / key


def describe(folder: Path, obj_root: Path, obj: str) -> dict:
    """What the folder is, read from its name / location and config.json (best effort; blanks where nothing says)."""
    name, key = folder.name, key_of(folder, obj_root)
    cfg = {}
    if (folder / "config.json").exists():
        try:
            cfg = json.loads((folder / "config.json").read_text())
        except json.JSONDecodeError:
            cfg = {}
    ref = next((p for p in (folder / "config.json", folder / "metrics.json", folder) if p.exists()), folder)
    date = datetime.datetime.fromtimestamp(ref.stat().st_mtime).strftime("%Y-%m-%d")
    if key.startswith("@vision_color_cue/") or key.startswith("@pooled_large_middle_ft/"):
        parts = key[1:].split("/")
        if parts[0] == "pooled_large_middle_ft":
            return {"path": key, "kind": "F/T GRU (pooled)", "inputs": "F/T, no pose, both objects", "data": "76 clips", "date": date}
        if parts[1] == "runs":
            return {"path": key, "kind": "attention heads (experiments)", "inputs": "SigLIP2 tokens, vision-only / fused variants", "data": "", "date": date}
        fam, enc = EXTERNAL[parts[1]]
        enc = enc or {"siglip2": "SigLIP2", "resnet18": "ResNet18"}.get(parts[2], parts[2])
        sub = f"[{HOLE_CAMS[SHORT[obj]]}]" if parts[1] != "vision_only_variants" else "[A left wrist]"
        tr = cfg.get("training")
        n = tr.get("episodes") if isinstance(tr, dict) else None
        return {"path": key, "kind": f"{fam}", "inputs": f"{enc} tokens, per hole, no pose {sub}", "data": f"{n} episodes" if n else "", "date": date}
    d = cfg.get("data") if isinstance(cfg.get("data"), dict) else {}
    pose = cfg.get("use_pose", d.get("features", {}).get("use_pose") if d else None)
    prov = cfg.get("provenance") if isinstance(cfg.get("provenance"), dict) else {}
    kind = kind_of(name)
    cams = [CAM.get(c, c) for c in cfg.get("cameras", []) or []]
    parts = []
    if kind == "F/T GRU":
        parts.append("F/T")
    elif kind == "vision (+F/T) GRU":
        parts.append("vision" if "noft" in name else "vision + F/T")
    elif kind in ("vision MLP", "vision TCN"):
        parts.append("vision" + (" (F/T off)" if cfg.get("use_ft") is False else ""))
    elif kind == "pose GRU":
        parts.append("relative pose")
    elif kind == "cross-validation":
        parts.append("metrics only")
    if pose is True and kind != "pose GRU":
        parts.append("+ pose")
    elif pose is False:
        parts.append("no pose")
    if cams:
        parts.append("[" + ", ".join(cams) + "]")
    n = prov.get("num_clips") or cfg.get("num_clips")
    return {"path": key, "kind": kind, "inputs": " ".join(parts), "data": f"{n} clips" if n else "", "date": date}


def has_model(p: Path) -> bool:
    return p.is_dir() and not p.is_symlink() and (any((p / f).exists() for f in ("config.json", "metrics.json")) or any(p.glob("*.pt")))


def scan(obj: str) -> list[Path]:
    """Model folders of this object: its runs* folders (a folder holding a config.json, metrics.json or weights directly), the attention-model folders of
    data/vision_color_cue for this object, and the folders shared by both objects."""
    obj_root, short = DATA / obj, SHORT[obj]
    found = []
    for runs in sorted(obj_root.glob("runs*")):
        if runs.is_dir():
            found += [p for p in sorted(runs.rglob("*")) if has_model(p)]
    for base in EXTERNAL:
        root = VC / base
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if has_model(p) and (base == "vision_only_variants" and obj == "place_large_cam" or base != "vision_only_variants" and p.name == short):
                found.append(p)
    if has_model(VC / "runs"):
        found.append(VC / "runs")
    pooled = DATA / "pooled_large_middle_ft" / "runs"
    if pooled.is_dir():
        found += [p for p in sorted(pooled.rglob("*")) if has_model(p)]
    return found


def render(obj: str, registry: dict, folders: list[Path], obj_root: Path) -> str:
    entries = {e["path"]: e for e in registry["entries"]}
    rows = {t: [] for t in TIERS}
    unassigned = []
    for f in folders:
        info = describe(f, obj_root, obj)
        e = entries.get(info["path"])
        if e is None:
            unassigned.append(info)
        else:
            rows[e["tier"]].append({**info, "role": e.get("role", ""), "note": e.get("note", "")})
    lines = [f"# Reward models: {obj}", "",
             f"Generated by `src/ptr/rewards/place/list_reward_models.py` from `models.json` (edit that file, not this one). Paths are relative to `data/{obj}/`; a leading `@` means relative to `data/` "
             f"(models outside the object folder). `models/<role>` links point at the deployed / reference folders.", "",
             "Tiers: **deployed** = used for the online RL reward; **reference** = kept (baselines, one per modality); **archive** = superseded, kept on disk; "
             "**scratch** = can be deleted once agreed; **unassigned** = not classified yet.", ""]
    desc = {"deployed": "Deployed", "reference": "Reference", "archive": "Archive", "scratch": "Scratch"}
    for t in TIERS:
        if not rows[t]:
            continue
        lines += [f"## {desc[t]} ({len(rows[t])})", "", "| Role | Path | Family | Inputs | Data | Date | Note |", "|---|---|---|---|---|---|---|"]
        for r in sorted(rows[t], key=lambda r: (r["role"] or "~", r["path"])):
            lines.append(f"| {r['role']} | `{r['path']}` | {r['kind']} | {r['inputs']} | {r['data']} | {r['date']} | {r['note']} |")
        lines.append("")
    if unassigned:
        lines += [f"## Unassigned ({len(unassigned)})", "", "Not classified yet.", "", "| Path | Family | Inputs | Data | Date |", "|---|---|---|---|---|"]
        for r in sorted(unassigned, key=lambda r: r["path"]):
            lines.append(f"| `{r['path']}` | {r['kind']} | {r['inputs']} | {r['data']} | {r['date']} |")
        lines.append("")
    lines += ["## Not reward models / not scanned", "",
              "- `data/place_large_cam/rl_models/` -- policy warm starts (F/T contact TCN, vision encoder heads), not reward models.",
              "- `data/vision_color_cue/{siglip2_*,resnet18_*}/` -- frozen-encoder token caches (large; regenerate with siglip_cache.py / resnet_cache.py).", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write MODELS.md and create the models/<role> symlinks (default: dry run)")
    ap.add_argument("--object", choices=OBJECTS, help="only this object")
    ap.add_argument("--list-unassigned", action="store_true", help="print the models that are not in models.json")
    args = ap.parse_args()
    for obj in ([args.object] if args.object else OBJECTS):
        obj_root = DATA / obj
        reg_path = obj_root / "models.json"
        registry = json.loads(reg_path.read_text()) if reg_path.exists() else {"entries": []}
        folders = scan(obj)
        known = {key_of(f, obj_root) for f in folders}
        problems, roles = [], {}
        for e in registry["entries"]:
            if e["tier"] not in TIERS:
                problems.append(f"bad tier {e['tier']!r}: {e['path']}")
            if e["path"] not in known:
                problems.append(f"registry path not found on disk: {e['path']}")
            if e["tier"] in ("deployed", "reference"):
                if not e.get("role"):
                    problems.append(f"deployed/reference entry without a role: {e['path']}")
                elif e["role"] in roles:
                    problems.append(f"role used twice: {e['role']}")
                roles[e.get("role")] = e["path"]
        counts = {t: sum(1 for e in registry["entries"] if e["tier"] == t) for t in TIERS}
        listed = {e["path"] for e in registry["entries"]}
        unassigned = sorted(k for k in known if k not in listed)
        print(f"{obj}: {len(folders)} model folders scanned; registry {counts}; unassigned {len(unassigned)}; problems {len(problems)}")
        for p in problems:
            print("  PROBLEM:", p)
        if args.list_unassigned:
            for f in folders:
                k = key_of(f, obj_root)
                if k in unassigned:
                    i = describe(f, obj_root, obj)
                    print(f"  {k} | {i['kind']} | {i['inputs']} | {i['data']} | {i['date']}")
        if not args.apply:
            continue
        if problems:
            print("  not applying: fix the registry first")
            continue
        (obj_root / "MODELS.md").write_text(render(obj, registry, folders, obj_root))
        link_dir = obj_root / "models"
        link_dir.mkdir(exist_ok=True)
        wanted = set()
        for role, path in roles.items():
            link = link_dir / role
            wanted.add(role)
            target = os.path.relpath(real_path(path, obj_root), link_dir)
            if link.is_symlink():
                if os.readlink(link) != target:
                    link.unlink(); link.symlink_to(target)
            elif link.exists():
                raise SystemExit(f"{link} exists and is not a symlink; not touching it")
            else:
                link.symlink_to(target)
        stale = [p.name for p in link_dir.iterdir() if p.is_symlink() and p.name not in wanted]
        for name in stale:           # only symlinks this tool made (role no longer in the registry); never a real file or folder
            (link_dir / name).unlink()
        print(f"  wrote {obj_root / 'MODELS.md'} and {len(roles)} links in {link_dir}" + (f" (removed {len(stale)} stale links)" if stale else ""))


if __name__ == "__main__":
    main()
