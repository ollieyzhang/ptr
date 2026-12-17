#!/bin/bash
# Robot-PC launcher for the PTR state-machine baseline: starts the two live debug viewers (pose/action + reward) in the
# background, THEN runs mmt_heuristic_baseline.py in the foreground -- same pattern as eval_actor.sh. The run settings
# (start-list file, number of episodes, calibrate-before-every-reset, trajectory length, output name) are NOT flags
# here: they are read from the task's config, e.g. BASELINE_DEFAULT in src/ptr/config/place_small_config.py
# (BaselineRunConfig). Edit that file to change a setting.
#
# Needs the mmt_zebase heuristic_baseline_tzkm0004 build (the Task window's "Baseline: start at held-object align +
# insert" option) and mmt_zebase UI logging ON. Per episode the script: (1) does the demonstration-based
# reset (no new mobile base calibration) to the next row of the start list, (2) asks you to tick the baseline option, select the
# demonstration and press Run in the Task window, then press Enter, (3) observes the success classifier for the fixed
# trajectory length (it ends early at the classifier's success), (4) asks you to stop the PTR task, then resets again.
# Protocol: calibrate the mobile base ONCE in the visualizer and leave the base parked. Add `-- --calibrate_each_episode` to
# calibrate before every reset instead; the per-episode delta is then logged and, with a fixed base, its spread is the pose-estimation error.
#
# Usage:
#   ./src/ptr/training/ptr_baseline.sh --task place_small --robot tzkm0004 [--no_viewers] [-- extra mmt_heuristic_baseline.py flags]
#   (place_middle / place_large: the same, with --task place_middle / --task place_large; in the Task window pick that object's demonstration, e.g. ...middle_metal_object... / ...large_metal_object...)
#
# Options:
#   --task TASK       task whose <task>_config.py holds BASELINE_DEFAULT: place_small, place_middle or place_large
#   --robot ROBOT     robot profile (tzkm0004)
#   --no_viewers      skip both live viewers (e.g. no display available)
#   -- FLAGS...       passed to mmt_heuristic_baseline.py, overriding the config for ONE run, e.g.
#                       -- --episodes 5 --calibrate_each_episode --tag test1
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
    echo "Usage: $0 --task TASK --robot ROBOT [--no_viewers] [-- extra mmt_heuristic_baseline.py flags]" >&2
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

echo "[ptr_baseline] repo root -> $REPO_ROOT"
echo "[ptr_baseline] task=$TASK  robot=$ROBOT  (settings: src/ptr/config/${TASK}_config.py BASELINE_DEFAULT)"

PIDS=()
CLEANED_UP=false
cleanup() {
    $CLEANED_UP && return
    CLEANED_UP=true
    echo ""
    echo "[ptr_baseline] stopping background viewers..."
    for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if $DO_VIEWERS; then
    "${PY[@]}" src/ptr/tests/pose_action_viewer_while_learning.py &
    PIDS+=($!)
    echo "[ptr_baseline] pose/action viewer started (pid $!)"

    "${PY[@]}" src/ptr/tests/reward_viewer_while_learning.py --task "$TASK" &
    PIDS+=($!)
    echo "[ptr_baseline] reward viewer started (pid $!)"
fi

# The baseline process (FOREGROUND): Ctrl+C, or the run finishing on its own, triggers the trap above and stops the viewers.
# Seat calibration ON by default (your protocol: seat the held object ONCE): at the first reset the env asks you to put the object into the seat and type 'yes', reads the Δ-corrected seated pose, and every
# later reset starts from a random pose around that true seat. It needs a valid mobile-base calibration from before (calibrate once in the visualizer). PTR_SEAT_CALIBRATION=0 turns it off.
export PTR_SEAT_CALIBRATION="${PTR_SEAT_CALIBRATION:-1}"
# Reset without a demonstration: every reset lifts the arm 5 cm, then moves straight to a random start (seat + x, y, yaw noise, same height as the seat).
# PTR_SEAT_POSE_RESET=0 goes back to the demonstration-based reset.
export PTR_SEAT_POSE_RESET="${PTR_SEAT_POSE_RESET:-1}"
echo "[ptr_baseline] starting the PTR state-machine baseline driver..."
"${PY[@]}" src/ptr/training/mmt_heuristic_baseline.py --task "$TASK" --robot "$ROBOT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
