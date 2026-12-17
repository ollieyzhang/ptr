#!/usr/bin/env python3
"""Set the compliant-controller gains of one gain-robustness cell in mmt_zebase (both arms).

Edits the wrench / pose / velocity gain-matrix diagonals in
    mmt/zebase/config/common/zzk_api_server.json
    mmt/zebase/config/tzkmc/common/teleop.json          (left and right arm blocks)
and nothing else. Default is a DRY RUN (prints the gains it would set and a diff); pass --apply to write.
After --apply, deploy to the robot and check the gains in the robot log before recording.

Cells (rot = x/y/z rotation, trans = x/y/z translation; translation wrench stays 0.05 in every cell):
    demo             rot wrench 4, rot pose/vel 4/8,   trans pose/vel 16/16   (the demo-collection gains, 4dc4c56a)
    wrench2          rot wrench 2
    pose16           rot pose/vel 16/16
    wrench2pose16    rot wrench 2, rot pose/vel 16/16                          (the robot default)
    wrench_rz4       rot wrench 2/2/4, rot pose/vel 16/16                      (default, but wrench rz 4; test set for place_middle_cam)
    rz_soft          rot wrench 2/2/4, rot pose 16/16/4, rot velocity 16/16/8  (default, softer around z rotation)
    pose_vel_rz      default wrench (rot 2), rot pose 16/16/4, rot velocity 16/16/8  (only pose/vel rz softer)
    xy4_8_rz         default wrench; pose x,y 4 and velocity x,y 8 (z stays 16); rot pose rz 4, rot velocity rz 8
    damp16_pose4     default wrench; velocity 16 everywhere; pose 4 on x, y, rz (z, rx, ry stay 16)
    damp16_rz32      damp16_pose4, but velocity rz 32 (more damping around z rotation)
    pose16_vel_rz32  default wrench; pose 16 everywhere; velocity 16 everywhere except rz 32
    large_shake      wrench 0.05,0.05,0.05 / 1,2,2; pose 16,16,4 / 16,16,16; velocity 16,16,16 / 32,32,16 (place_large_cam, 2026-11-21: shaking in contact before insertion)
    trans4_8         trans pose/vel 4/8
    trans4_16        trans pose/vel 4/16
    trans16_32       trans pose/vel 16/32
Usage: python <this file> <cell> [--apply] [--repo /home/yanzhang/Documents/mmt_zebase]
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

FILES = ["mmt/zebase/config/common/zzk_api_server.json", "mmt/zebase/config/tzkmc/common/teleop.json"]
BASE = dict(wrench=(0.05, 4.0), pose=(16.0, 4.0), velocity=(16.0, 8.0))   # (translation, rotation) diagonal values
CELLS = {
    "demo": {},
    "wrench2": dict(wrench=(0.05, 2.0)),
    "pose16": dict(pose=(16.0, 16.0), velocity=(16.0, 16.0)),
    "wrench2pose16": dict(wrench=(0.05, 2.0), pose=(16.0, 16.0), velocity=(16.0, 16.0)),
    "wrench_rz4": dict(wrench=(0.05, (2.0, 2.0, 4.0)), pose=(16.0, 16.0), velocity=(16.0, 16.0)),
    "rz_soft": dict(wrench=(0.05, (2.0, 2.0, 4.0)), pose=(16.0, (16.0, 16.0, 4.0)), velocity=(16.0, (16.0, 16.0, 8.0))),
    "pose_vel_rz": dict(wrench=(0.05, 2.0), pose=(16.0, (16.0, 16.0, 4.0)), velocity=(16.0, (16.0, 16.0, 8.0))),
    "xy4_8_rz": dict(wrench=(0.05, 2.0), pose=((4.0, 4.0, 16.0), (16.0, 16.0, 4.0)), velocity=((8.0, 8.0, 16.0), (16.0, 16.0, 8.0))),
    "damp16_pose4": dict(wrench=(0.05, 2.0), pose=((4.0, 4.0, 16.0), (16.0, 16.0, 4.0)), velocity=(16.0, 16.0)),
    "damp16_rz32": dict(wrench=(0.05, 2.0), pose=((4.0, 4.0, 16.0), (16.0, 16.0, 4.0)), velocity=(16.0, (16.0, 16.0, 32.0))),
    "pose16_vel_rz32": dict(wrench=(0.05, 2.0), pose=(16.0, 16.0), velocity=(16.0, (16.0, 16.0, 32.0))),
    "large_shake": dict(wrench=(0.05, (1.0, 2.0, 2.0)), pose=((16.0, 16.0, 4.0), 16.0), velocity=(16.0, (32.0, 32.0, 16.0))),
    "trans4_8": dict(pose=(4.0, 4.0), velocity=(8.0, 8.0)),
    "trans4_16": dict(pose=(4.0, 4.0), velocity=(16.0, 8.0)),
    "trans16_32": dict(pose=(16.0, 4.0), velocity=(32.0, 8.0)),
}
BLOCK = re.compile(r'("(wrench|pose|velocity)_gain_matrix"\s*:\s*\{\s*"data"\s*:\s*\[)(.*?)(\]\s*\})', re.S)


def gains(cell):
    g = {k: v for k, v in BASE.items()}
    g.update(CELLS[cell])
    return g


ROW = re.compile(r"\[([^\[\]]*)\]")


def rewrite(text, g):
    """Change only the diagonal numbers that differ from the target; all other text (indent, '4' vs '4.0') stays."""
    def sub_block(m):
        trans, rot = g[m.group(2)]
        body, row_i = m.group(3), [0]

        def sub_row(r):
            i = row_i[0]
            row_i[0] += 1
            cells = r.group(1).split(",")
            pick = lambda v, k: v[k] if isinstance(v, (tuple, list)) else v
            target = pick(trans, i) if i < 3 else pick(rot, i - 3)
            if abs(float(cells[i]) - target) > 1e-12:
                lead = re.match(r"\s*", cells[i]).group(0)
                cells[i] = f"{lead}{target}"
            return "[" + ",".join(cells) + "]"
        return m.group(1) + ROW.sub(sub_row, body) + m.group(4)
    return BLOCK.sub(sub_block, text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", choices=sorted(CELLS))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--repo", type=Path, default=Path.home() / "Documents/mmt_zebase")
    args = ap.parse_args()
    g = gains(args.cell)
    print(f"cell {args.cell}: " + ", ".join(f"{k} trans {v[0]} / rot {v[1]}" for k, v in g.items()))
    for rel in FILES:
        p = args.repo / rel
        old = p.read_text()
        new = rewrite(old, g)
        n = len(BLOCK.findall(old))
        print(f"{rel}: {n} gain blocks")
        diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0))
        print("\n".join(diff) if diff else "  (no change)")
        if args.apply and new != old:
            p.write_text(new)
            print("  written")
    if not args.apply:
        print("dry run: nothing written (use --apply)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
