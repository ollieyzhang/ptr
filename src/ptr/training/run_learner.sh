#!/bin/bash
# Learner-side launcher for an online-RL run: starts the learner training
# process itself, a background log-sync loop pulling the actor's CSV/
# meta.json from the robot PC, and a live-updating plot viewer (all 6 panels,
# see tests/plot_onlinerl_loop_live.py) -- ALL from this ONE script, so this
# is the only thing you need to run on the learner PC. The actor side (robot
# PC) is a SEPARATE script, run there instead.
#
# The log sync uses plain rsync-over-SSH in its own background loop -- NOT
# the actor<->learner agentlace connection: that connection is latency-
# sensitive (keeps a 5Hz control loop and the learner's ~30-70/s gradient-
# update loop synchronized), and this is bulk, non-critical monitoring data.
# rsync's own checksum-based incremental transfer already gives "only copy
# what changed" for free, and running it as a separate process means a
# network hiccup here can't touch training at all. Only *.csv/*.meta.json are
# pulled (checkpoint_*/ dirs and the *.pkl replay/demo buffer snapshots are
# excluded -- huge, and not needed for plotting).
#
# On exit (Ctrl+C, or the learner process itself finishing -- e.g. via
# --stop_patience_episodes, see mmt_online_rl.py), the sync loop and plot
# viewer are stopped together (see the trap below) -- nothing is left running
# in the background after this script ends.
#
# Usage:
#   ./run_learner.sh <checkpoint_path, relative to repo root> [options] -- [extra flags for --learner]
#
# Options (all have defaults matching this project's current robot-PC setup):
#   --train_script PATH     Which training entry point to run (default:
#                            src/ptr/training/mmt_online_rl.py -- pass
#                            src/ptr/training/mmt_online_rl_residual.py for a
#                            residual-RL run instead).
#   --remote_host HOST      Robot PC SSH host (default: tzkm0004.local).
#   --remote_user USER      Robot PC SSH user (default: user).
#   --remote_repo_root DIR  Robot PC's ptr repo root (default: /home/user/code/ptr).
#   --sync_interval SEC     Log-sync interval, seconds (default: 60).
#   --plot_interval SEC     Live-plot refresh interval, seconds (default: 60).
#   --no_plot               Skip the live plot viewer (e.g. no display available).
#   --gains_tag TAG         mmt_zebase git tag the learner's controller-gains check compares the
#                            checkout with (exported as PTR_ZEBASE_GAINS_TAG; default: unset = the
#                            task config's own tag). E.g. place_large_cam test run:
#                            --gains_tag ptr-place_large_cam-gains-test
#
# Examples:
#   # plain place_small run
#   ./run_learner.sh src/ptr/training/outputs/place_small_v6 -- --task place_small
#
#   # residual place_small run
#   ./run_learner.sh src/ptr/training/outputs/place_small_residual_v2 \
#       --train_script src/ptr/training/mmt_online_rl_residual.py -- --task place_small
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <checkpoint_path relative to repo root> [options] -- [extra --learner flags]" >&2
    exit 1
fi

CKPT_REL="$1"; shift

TRAIN_SCRIPT="src/ptr/training/mmt_online_rl.py"
REMOTE_HOST="tzkm0004.local"
REMOTE_USER="user"
REMOTE_REPO_ROOT="/home/user/code/ptr"
SYNC_INTERVAL=60
PLOT_INTERVAL=60
DO_PLOT=true
GAINS_TAG=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --train_script) TRAIN_SCRIPT="$2"; shift 2 ;;
        --remote_host) REMOTE_HOST="$2"; shift 2 ;;
        --remote_user) REMOTE_USER="$2"; shift 2 ;;
        --remote_repo_root) REMOTE_REPO_ROOT="$2"; shift 2 ;;
        --sync_interval) SYNC_INTERVAL="$2"; shift 2 ;;
        --plot_interval) PLOT_INTERVAL="$2"; shift 2 ;;
        --no_plot) DO_PLOT=false; shift ;;
        --gains_tag) GAINS_TAG="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
# CKPT_REL is meant to be repo-relative (matching every other script's own
# convention), but handle an absolute path too rather than silently
# double-concatenating into something wrong.
if [[ "$CKPT_REL" = /* ]]; then
    LOCAL_DIR="$CKPT_REL"
else
    LOCAL_DIR="$REPO_ROOT/$CKPT_REL"
fi
mkdir -p "$LOCAL_DIR"

echo "[run_learner] repo root      -> $REPO_ROOT"
echo "[run_learner] checkpoint_path -> $LOCAL_DIR"
echo "[run_learner] training script -> $TRAIN_SCRIPT"

PIDS=()
CLEANED_UP=false
cleanup() {
    $CLEANED_UP && return
    CLEANED_UP=true
    echo ""
    echo "[run_learner] stopping background processes..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Log sync loop (background).
(
    REMOTE_DIR="$REMOTE_USER@$REMOTE_HOST:$REMOTE_REPO_ROOT/$CKPT_REL/"
    while true; do
        rsync -a --include='*.csv' --include='*.meta.json' --exclude='*' \
            "$REMOTE_DIR" "$LOCAL_DIR/" \
            && echo "[sync] $(date +%H:%M:%S) synced" \
            || echo "[sync] $(date +%H:%M:%S) rsync failed (will retry next cycle)"
        sleep "$SYNC_INTERVAL"
    done
) &
PIDS+=($!)
echo "[run_learner] log sync started (pid $!, every ${SYNC_INTERVAL}s)"

# 2. Live plot viewer (background, own window).
if $DO_PLOT; then
    uv run python src/ptr/tests/plot_onlinerl_loop_live.py \
        --dir "$LOCAL_DIR" --interval "$PLOT_INTERVAL" &
    PIDS+=($!)
    echo "[run_learner] live plot viewer started (pid $!, every ${PLOT_INTERVAL}s)"
fi

# 3. Learner training process (FOREGROUND) -- this script blocks here; Ctrl+C
#    (or the learner exiting on its own) triggers the trap above, stopping
#    the sync loop + plot viewer too.
if [ -n "$GAINS_TAG" ]; then
    export PTR_ZEBASE_GAINS_TAG="$GAINS_TAG"
    echo "[run_learner] gains tag       -> $GAINS_TAG"
fi
echo "[run_learner] starting learner..."
uv run python "$TRAIN_SCRIPT" --learner --checkpoint_path "$CKPT_REL" "${EXTRA_ARGS[@]}"
