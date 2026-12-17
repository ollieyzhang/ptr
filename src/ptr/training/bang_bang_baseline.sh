#!/bin/bash
# Robot-PC launcher for the bang-bang baseline: starts the two live debug viewers (pose/action + reward) in the
# background, THEN runs mmt_bang_bang_baseline.py in the foreground -- same pattern as eval_actor.sh. The run settings
# (start-list file, number of episodes, calibrate-before-every-reset, trajectory length, output name) are NOT flags
# here: they are read from the task's config, e.g. BASELINE_DEFAULT in src/ptr/config/place_small_config.py
# (BaselineRunConfig); the bang-bang motion itself (speeds, x-and-y-first rule, 5 mm tolerance) is
# PlaceResidualConfig in the same file. Edit that file to change a setting.
#
# Real-world deployment protocol (default, BASELINE_DEFAULT.calibrate_each_episode = True): you park the mobile base by
# hand and leave it fixed; every episode then runs  mobile-base calibration -> demonstration-based reset on the
# estimated pose -> bang-bang insertion, from the next row of the shared start list. The per-episode calibration (the
# jig pose estimate) is logged; with a fixed base its spread is the pose-estimation error.
#
# Usage:
#   ./src/ptr/training/bang_bang_baseline.sh --task place_small --robot tzkm0004 [--no_viewers] [-- extra mmt_bang_bang_baseline.py flags]
#
# Options:
#   --task TASK       task whose <task>_config.py holds BASELINE_DEFAULT (place_small)
#   --robot ROBOT     robot profile (tzkm0004)
#   --no_viewers      skip both live viewers (e.g. no display available)
#   -- FLAGS...       passed to mmt_bang_bang_baseline.py, overriding the config for ONE run, e.g.
#                       -- --episodes 5 --nocalibrate_each_episode --noxy_first --xy_tolerance 0.003 --tag test1
#
# Output: src/ptr/training/baseline_outputs/<tag_prefix>_<timestamp>/{ticks.csv,episodes.csv,meta.json}
set -euo pipefail

TASK=""
ROBOT=""
DO_VIEWERS=true
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --task) TASK="$2"; shift 2 ;;
        --robot) ROBOT="$2"; shift 2 ;;
        --no_viewers) DO_VIEWERS=false; shift ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TASK" ] || [ -z "$ROBOT" ]; then
    echo "Usage: $0 --task TASK --robot ROBOT [--no_viewers] [-- extra mmt_bang_bang_baseline.py flags]" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

# `uv run python` as in eval_actor.sh; fall back to the repo's .venv if uv is not on PATH (non-login shells).
if command -v uv >/dev/null 2>&1; then
    PY=(uv run python)
elif [ -x "$HOME/.local/bin/uv" ]; then
    PY=("$HOME/.local/bin/uv" run python)
else
    PY=("$REPO_ROOT/.venv/bin/python")
fi

echo "[bang_bang_baseline] repo root -> $REPO_ROOT"
echo "[bang_bang_baseline] task=$TASK  robot=$ROBOT  (settings: src/ptr/config/${TASK}_config.py BASELINE_DEFAULT)"

PIDS=()
CLEANED_UP=false
cleanup() {
    $CLEANED_UP && return
    CLEANED_UP=true
    echo ""
    echo "[bang_bang_baseline] stopping background viewers..."
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if $DO_VIEWERS; then
    "${PY[@]}" src/ptr/tests/pose_action_viewer_while_learning.py &
    PIDS+=($!)
    echo "[bang_bang_baseline] pose/action viewer started (pid $!)"

    "${PY[@]}" src/ptr/tests/reward_viewer_while_learning.py --task "$TASK" &
    PIDS+=($!)
    echo "[bang_bang_baseline] reward viewer started (pid $!)"
fi

# The baseline process (FOREGROUND): Ctrl+C, or the run finishing on its own, triggers the trap above and stops the viewers.
# No seat-calibration prompt here by default: the baseline calibrates the base before every reset (so there is no valid calibration at the first reset, which the prompt needs). Run with PTR_SEAT_CALIBRATION=1 to ask for it.
export PTR_SEAT_CALIBRATION="${PTR_SEAT_CALIBRATION:-0}"
echo "[bang_bang_baseline] starting the bang-bang baseline..."
"${PY[@]}" src/ptr/training/mmt_bang_bang_baseline.py --task "$TASK" --robot "$ROBOT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
