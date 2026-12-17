#!/usr/bin/env bash
# Record the screen with ffmpeg's X11 grab while running mmt_online_rl_eval.py
# (src/ptr/training/ -- the absl-flags eval sibling of mmt_online_rl.py; this
# script used to wrap the now-superseded src/ptr/tests/6evaluate_onlinerl.py,
# which hardcoded agent kwargs instead of reading them off the task's own
# hyperparams and so broke restoring a checkpoint trained with a non-default
# critic_ensemble_size, e.g. place's).
#
# Why not GNOME's built-in screen recorder: on this machine it fails outright --
# pipewire can't negotiate a capture format with the NVIDIA RTX 5090 (driver
# 580.65.06): journalctl shows `pw.link negotiating -> error (no more input
# formats)` then `gnome-shell: Error starting screencast` on every attempt. ffmpeg's
# x11grab reads the X display directly, bypassing pipewire/GNOME's screencast path
# and the NVIDIA driver's DMA-BUF negotiation entirely -- confirmed working here.
#
# The video and the eval's CSV/meta.json share one filename stem (a timestamp tag
# generated ONCE below, passed to mmt_online_rl_eval.py via --tag) and start within
# a fraction of a second of each other, so no manual wall-clock sync is needed. The
# video is saved INSIDE --checkpoint_path too (mmt_online_rl_eval.py's own
# convention for its CSV/meta.json -- see _run_output_path), so every artifact this
# eval run produced lives in one folder alongside the checkpoint it evaluated.
#
# Usage: pass the same args you'd give mmt_online_rl_eval.py (--checkpoint_path
# is REQUIRED, same as that script), e.g.:
#   src/ptr/tests/record_eval.sh --task place_small \
#       --checkpoint_path src/ptr/training/outputs/place_small_20260908v3.1 \
#       --robot loopback --episodes 10
#
# Ctrl+C stops both the eval process and the recording; ffmpeg gets a graceful
# SIGINT (not SIGKILL) so the .mp4 trailer is written and the file isn't corrupted.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINING_DIR="$(cd "$SCRIPT_DIR/../training" && pwd)"

# Pull --task (for the filename tag) and --checkpoint_path (for the video's
# save location -- must match what mmt_online_rl_eval.py will resolve) out of
# the passthrough args; that script parses the full "$@" itself for everything
# else.
TASK="reach"
CKPT_PATH=""
args=("$@")
for i in "${!args[@]}"; do
    case "${args[$i]}" in
        --task) TASK="${args[$((i + 1))]}" ;;
        --task=*) TASK="${args[$i]#--task=}" ;;
        --checkpoint_path) CKPT_PATH="${args[$((i + 1))]}" ;;
        --checkpoint_path=*) CKPT_PATH="${args[$i]#--checkpoint_path=}" ;;
    esac
done
if [[ -z "$CKPT_PATH" ]]; then
    echo "[record_eval] --checkpoint_path is required (mmt_online_rl_eval.py has no auto-default)." >&2
    exit 1
fi

OUT_DIR="$CKPT_PATH"
mkdir -p "$OUT_DIR"

TAG="${TASK}_$(date +%Y%m%d_%H%M%S)"
VIDEO_PATH="$OUT_DIR/onlinerl_eval_${TAG}.mp4"

RES="$(xrandr --current 2>/dev/null | grep '\*' | head -1 | awk '{print $1}')"
RES="${RES:-1920x1080}"

echo "[record_eval] recording -> $VIDEO_PATH (res=$RES, display=$DISPLAY)"

ffmpeg -y -video_size "$RES" -framerate 30 -f x11grab -i "$DISPLAY" \
    -c:v libx264 -preset ultrafast -crf 18 "$VIDEO_PATH" -loglevel error &
FFMPEG_PID=$!

cleanup() {
    if kill -0 "$FFMPEG_PID" 2>/dev/null; then
        kill -INT "$FFMPEG_PID"     # graceful stop -- ffmpeg writes the trailer, not a hard kill
        wait "$FFMPEG_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

sleep 0.5   # let ffmpeg actually start capturing before the eval begins

uv run python "$TRAINING_DIR/mmt_online_rl_eval.py" --tag "$TAG" "$@" && EVAL_STATUS=0 || EVAL_STATUS=$?

cleanup
trap - EXIT INT TERM

echo "[record_eval] video saved -> $VIDEO_PATH"
exit "$EVAL_STATUS"
