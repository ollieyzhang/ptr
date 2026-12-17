#!/bin/bash
# Actor-side launcher for an online-RL run: starts the two live debug viewers
# (pose/action + reward -- see tests/pose_action_viewer_while_learning.py and
# tests/reward_viewer_while_learning.py) in the background, THEN starts the
# actor training process in the foreground, connecting to the learner at
# --ip. Run this ON THE ROBOT PC -- the learner-side script (run_learner.sh)
# is separate, run on the learner PC instead.
#
# Both viewers have NO robot/ZZK connection of their own -- they only draw
# whatever the actor process already computed and published over a
# lightweight Unix-socket IPC (see each viewer's own docstring); starting
# them BEFORE the actor isn't required for correctness (both block/retry
# their connection until the publisher comes up), just convenient so the
# windows are already open when the actor starts collecting.
#
# On exit (Ctrl+C, or the actor process finishing on its own -- e.g.
# --actor_max_steps), both viewers are stopped together (see the trap below)
# -- nothing is left running in the background after this script ends.
#
# Usage:
#   ./run_actor.sh <checkpoint_path, relative to repo root> --task TASK --robot ROBOT [options] -- [extra --actor flags]
#
# Options:
#   --train_script PATH   Which training entry point to run (default:
#                          src/ptr/training/mmt_online_rl.py -- pass
#                          src/ptr/training/mmt_online_rl_residual.py for a
#                          residual-RL run instead -- must match whichever
#                          --train_script run_learner.sh used for this SAME
#                          --checkpoint_path).
#   --ip HOST              Learner PC's IP/hostname (default: yan-pc.local).
#   --no_viewers           Skip both live viewers (e.g. no display available).
#   --gains_tag TAG        mmt_zebase git tag the controller-gains check compares the checkout with
#                          (exported as PTR_ZEBASE_GAINS_TAG; default: unset = the task config's own tag).
#                          E.g. on tzkm0004: --gains_tag ptr-place_middle-gains-tzkm0004
#
# Examples:
#   # plain place_small run, real robot
#   ./run_actor.sh src/ptr/training/outputs/place_small_v6 --task place_small --robot tzkm0004
#
#   # residual place_small run, real robot
#   ./run_actor.sh src/ptr/training/outputs/place_small_residual_v2 --task place_small --robot tzkm0004 \
#       --train_script src/ptr/training/mmt_online_rl_residual.py -- --actor_max_steps 100000
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <checkpoint_path relative to repo root> --task TASK --robot ROBOT [options] -- [extra --actor flags]" >&2
    exit 1
fi

CKPT_REL="$1"; shift

TRAIN_SCRIPT="src/ptr/training/mmt_online_rl.py"
TASK=""
ROBOT=""
IP="yan-pc.local"
DO_VIEWERS=true
GAINS_TAG=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --train_script) TRAIN_SCRIPT="$2"; shift 2 ;;
        --task) TASK="$2"; shift 2 ;;
        --robot) ROBOT="$2"; shift 2 ;;
        --ip) IP="$2"; shift 2 ;;
        --no_viewers) DO_VIEWERS=false; shift ;;
        --gains_tag) GAINS_TAG="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$TASK" ] || [ -z "$ROBOT" ]; then
    echo "Both --task and --robot are required." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"
# CKPT_REL is meant to be repo-relative (matching run_learner.sh's own
# convention), but handle an absolute path too rather than silently
# double-concatenating into something wrong.
if [[ "$CKPT_REL" = /* ]]; then
    LOCAL_DIR="$CKPT_REL"
else
    LOCAL_DIR="$REPO_ROOT/$CKPT_REL"
fi

echo "[run_actor] repo root       -> $REPO_ROOT"
echo "[run_actor] checkpoint_path -> $LOCAL_DIR"
echo "[run_actor] training script -> $TRAIN_SCRIPT"
echo "[run_actor] task=$TASK  robot=$ROBOT  learner ip=$IP"

PIDS=()
CLEANED_UP=false
cleanup() {
    $CLEANED_UP && return
    CLEANED_UP=true
    echo ""
    echo "[run_actor] stopping background viewers..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Pose/action viewer (background, own window) -- place-only today (see its
#    own docstring: hardcoded default address matches PlaceSmallEnv specifically).
# 2. Reward viewer (background, own window) -- needs --task to pick the right
#    success_prob_threshold for its probability bar's green/red split.
if $DO_VIEWERS; then
    POSE_VIEWER_TASK_ARGS=()
    case "$TASK" in   # the pose viewer draws the task's own safety box (its --task choices)
        place_small|place_middle_cam|place_large_cam) POSE_VIEWER_TASK_ARGS=(--task "$TASK") ;;
    esac
    uv run python src/ptr/tests/pose_action_viewer_while_learning.py "${POSE_VIEWER_TASK_ARGS[@]}" &
    PIDS+=($!)
    echo "[run_actor] pose/action viewer started (pid $!)"

    uv run python src/ptr/tests/reward_viewer_while_learning.py --task "$TASK" &
    PIDS+=($!)
    echo "[run_actor] reward viewer started (pid $!)"
fi

# 3. Actor training process (FOREGROUND) -- this script blocks here; Ctrl+C
#    (or the actor exiting on its own, e.g. --actor_max_steps) triggers the
#    trap above, stopping both viewers too.
if [ -n "$GAINS_TAG" ]; then
    export PTR_ZEBASE_GAINS_TAG="$GAINS_TAG"
    echo "[run_actor] gains tag       -> $GAINS_TAG"
fi
echo "[run_actor] starting actor..."
uv run python "$TRAIN_SCRIPT" --actor --ip "$IP" --task "$TASK" --robot "$ROBOT" \
    --checkpoint_path "$CKPT_REL" "${EXTRA_ARGS[@]}"
