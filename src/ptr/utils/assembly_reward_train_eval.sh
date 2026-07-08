#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Interactive training / evaluation for the assembly-reward success classifier.
#
# Consumes the labeled clips produced by assembly_reward_demo_preprocessing.sh
# (data/episodes/<DATE>/dataset/*_clean_contact.npz) and drives
# libs/insertion_detection/train.py with the converged StatefulGRU + wrench-encoder
# config.
#
# Flow:
#   Preamble   : confirm config + output dir
#   Stage A    : pick which <DATE>/dataset folders to train / evaluate on
#   Mode loop  : repeatedly pick a mode and run it (so you can e.g. CHECK the
#                metrics, then TRAIN a deployment model, without restarting):
#                  [1] CHECK / EVALUATE  -> LOEO CV (no --train-final); prints the
#                                           held-out ROC-AUC / PR-AUC / F1.
#                  [2] TRAIN FINAL       -> one model on ALL episodes for online
#                                           use (--train-final); model_final.pt.
#                  [q] done training
#   Post-train : optionally run inference videos of the trained model over a
#                (possibly different) user-selected dataset, via
#                scripts/generate_inference_video.py.
#
# Multiple DATEs for training: train.py takes ONE --data_dir and globs *.npz
# non-recursively, so when >1 date is selected we stage a directory of symlinks
# named <DATE>_<clip>.npz (keeps LOEO episode groups distinct across dates).
#
# Environment overrides (all optional):
#   PYTHON       python launcher                       (default python3)
#   CONFIG       train.py --config                     (default configs/stateful_gru_wrench_encoder.yaml)
#   OUTPUT_DIR   run/output dir                        (default <repo>/data/runs)
#   SEG_GLOB     clip glob within each dataset/ folder (default *_clean_contact.npz)
#   VID_TAG      subfolder under <DATE>/videos/ for inference videos (default: config name)
# =============================================================================

# ---------------------------------------------------------------------------
# Locations (this script lives in <repo>/src/ptr/utils)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"

DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
EPISODES_DIR="$DATA_DIR/episodes"
INSERTION_DIR="$PROJECT_ROOT/libs/insertion_detection"
TRAIN_SCRIPT="$INSERTION_DIR/train.py"
INFER_VIDEO_SCRIPT="$INSERTION_DIR/scripts/generate_inference_video.py"

# Where symlink dirs are staged when combining multiple dates. Kept OUT of
# OUTPUT_DIR so the "newest run" lookup after a check run stays unambiguous.
STAGE_ROOT="$DATA_DIR/_staged_datasets"

# ---------------------------------------------------------------------------
# Keys (defaults; edited interactively)
# ---------------------------------------------------------------------------
CONFIG="${CONFIG:-$INSERTION_DIR/configs/stateful_gru_wrench_encoder.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_DIR/runs}"
SEG_GLOB="${SEG_GLOB:-*_clean_contact.npz}"
VID_TAG="${VID_TAG:-}"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
YELLOW=$'\033[33m'
BOLD=$'\033[1m'
RESET=$'\033[0m'

banner() {  # $1 = title
  echo
  echo "════════════════════════════════════════════════════════════════"
  echo "  $1"
  echo "════════════════════════════════════════════════════════════════"
}

ask_var() {  # $1 = var name, $2 = label  (Enter keeps current value)
  local cur="${!1}" reply
  read -r -p "    ${2} [${cur}]: " reply
  [[ -n "$reply" ]] && printf -v "$1" '%s' "$reply"
}

yesno() {  # $1 = prompt, $2 = default (Y/N) -> return 0 = yes
  local reply def="${2:-N}" hint
  [[ "$def" == "Y" ]] && hint="[Y/n]" || hint="[y/N]"
  read -r -p "  ${1} ${hint}: " reply
  reply="${reply:-$def}"
  case "$reply" in y|Y) return 0 ;; *) return 1 ;; esac
}

count_clips() {  # $1 = dataset dir -> echo number of SEG_GLOB clips
  local d="$1" n=0
  shopt -s nullglob
  local f=( "$d"/$SEG_GLOB )
  n=${#f[@]}
  shopt -u nullglob
  echo "$n"
}

find_newest() {  # $1 = filename -> echo the dir under OUTPUT_DIR whose $1 is newest
  find "$OUTPUT_DIR" -maxdepth 2 -name "$1" -printf '%T@ %h\n' 2>/dev/null \
    | sort -rn | head -1 | cut -d' ' -f2-
}

# --- dataset discovery + reusable selection prompt -------------------------
DATES=(); DATASET_DIRS=(); CLIP_COUNTS=()
discover_datasets() {
  DATES=(); DATASET_DIRS=(); CLIP_COUNTS=()
  shopt -s nullglob
  for d in "$EPISODES_DIR"/*/; do
    local name ds n
    name="$(basename "$d")"
    ds="$d/dataset"
    [[ -d "$ds" ]] || continue
    n="$(count_clips "$ds")"
    (( n > 0 )) || continue
    DATES+=( "$name" ); DATASET_DIRS+=( "$ds" ); CLIP_COUNTS+=( "$n" )
  done
  shopt -u nullglob
}

# Reads a selection and sets the global SEL_IDX array. $1 = prompt label.
SEL_IDX=()
prompt_selection() {
  local raw tok
  echo "  Available datasets (folder -> #clips):"
  local i
  for i in "${!DATES[@]}"; do
    printf "    [%d] %-16s %4s clips\n" "$i" "${DATES[$i]}" "${CLIP_COUNTS[$i]}"
  done
  echo
  read -r -p "  ${1:-selection} (e.g. '0 2' or '0,2', or 'all') [all]: " raw
  raw="${raw:-all}"
  SEL_IDX=()
  if [[ "$raw" == "all" ]]; then
    SEL_IDX=( "${!DATES[@]}" )
  else
    for tok in ${raw//,/ }; do
      if [[ "$tok" =~ ^[0-9]+$ ]] && (( tok < ${#DATES[@]} )); then
        SEL_IDX+=( "$tok" )
      else
        echo "  ignoring invalid selection: '$tok'" >&2
      fi
    done
  fi
}

# Build the single --data_dir train.py reads from the current SEL_IDX,
# staging a symlink dir when more than one date is selected. Sets DATA_DIR_ARG.
build_train_data_dir() {
  local i label="" total=0 f
  if (( ${#SEL_IDX[@]} == 1 )); then
    i="${SEL_IDX[0]}"
    DATA_DIR_ARG="${DATASET_DIRS[$i]}"
    echo "  Using: ${DATES[$i]} (${CLIP_COUNTS[$i]} clips) -> $DATA_DIR_ARG"
    return
  fi
  # Multiple dates: symlink with date-prefixed names so LOEO groups stay distinct.
  for i in "${SEL_IDX[@]}"; do label+="${DATES[$i]}_"; done
  label="${label%_}"
  DATA_DIR_ARG="$STAGE_ROOT/$label"
  rm -rf -- "$DATA_DIR_ARG"; mkdir -p -- "$DATA_DIR_ARG"
  shopt -s nullglob
  for i in "${SEL_IDX[@]}"; do
    for f in "${DATASET_DIRS[$i]}"/$SEG_GLOB; do
      ln -s "$f" "$DATA_DIR_ARG/${DATES[$i]}_$(basename "$f")"
      (( total++ )) || true
    done
  done
  shopt -u nullglob
  echo "  Combining ${#SEL_IDX[@]} dates ($total clips) via symlinks ->"
  echo "    $DATA_DIR_ARG"
}

# ---------------------------------------------------------------------------
# Preamble
# ---------------------------------------------------------------------------
banner "Assembly-reward training / evaluation"
echo "  PROJECT_ROOT : $PROJECT_ROOT"
echo "  Train script : $TRAIN_SCRIPT"
echo "  Config       : $CONFIG"
echo "  Output dir   : $OUTPUT_DIR"
[[ -f "$TRAIN_SCRIPT" ]] || echo "  WARNING: train.py not found at $TRAIN_SCRIPT" >&2
[[ -f "$CONFIG" ]]       || echo "  WARNING: config not found at $CONFIG" >&2
if yesno "Edit config / output dir?" N; then
  ask_var CONFIG     "train config (.yaml)"
  ask_var OUTPUT_DIR "output/run dir"
fi

discover_datasets
if (( ${#DATES[@]} == 0 )); then
  echo "  No dataset folders with ${SEG_GLOB} found under $EPISODES_DIR"
  echo "  Run assembly_reward_demo_preprocessing.sh (stage 5) first."
  exit 1
fi

# ===========================================================================
# Training - pick a mode FIRST (q = skip training entirely and go to eval).
# Dataset selection is deferred until the first time you actually train, and
# is then reused for the rest of the loop.
# ===========================================================================
DATA_DIR_ARG=""   # set lazily on the first training run
LAST_CKPT=""      # set to model_final.pt after a TRAIN FINAL run
while true; do
  banner "Training · [1] check (LOEO)  [2] train-final  [q] skip / done"
  echo "  [1] CHECK / EVALUATE  — LOEO cross-validation, prints ROC-AUC / PR-AUC / F1"
  echo "  [2] TRAIN FINAL       — one deployment model on all episodes (--train-final)"
  echo "  [q] skip / done training — go straight to inference-video evaluation"
  read -r -p "  choice [1]: " MODE
  MODE="${MODE:-1}"
  case "$MODE" in
    1) MODE_NAME="check (LOEO)"; TRAIN_FINAL=0 ;;
    2) MODE_NAME="train-final";  TRAIN_FINAL=1 ;;
    q|Q) break ;;
    *) echo "  unrecognized choice '$MODE'"; continue ;;
  esac

  # Select the training dataset the first time we actually train; reuse after.
  if [[ -z "$DATA_DIR_ARG" ]]; then
    banner "Select dataset(s) for training"
    prompt_selection "training selection"
    if (( ${#SEL_IDX[@]} == 0 )); then
      echo "  Nothing selected — back to menu."
      continue
    fi
    build_train_data_dir
  fi

  CMD=( "$PYTHON" "$TRAIN_SCRIPT"
        --config "$CONFIG"
        --data_dir "$DATA_DIR_ARG"
        --output_dir "$OUTPUT_DIR" )
  (( TRAIN_FINAL == 1 )) && CMD+=( --train-final )

  echo
  echo "  Mode    : $MODE_NAME"
  echo "  Data    : $DATA_DIR_ARG"
  echo "  Command : ${CMD[*]}"
  if ! yesno "Run now?" Y; then
    echo "  (not run)"
    continue
  fi

  mkdir -p -- "$OUTPUT_DIR"
  ( cd "$PROJECT_ROOT" && "${CMD[@]}" )

  if (( TRAIN_FINAL == 1 )); then
    run_dir="$(find_newest model_final.pt)"
    banner "Final model trained"
    if [[ -n "$run_dir" ]]; then
      LAST_CKPT="$run_dir/model_final.pt"
      echo "  Deployment artifacts in: $run_dir"
      echo "    model_final.pt  scaler.pkl  config.json"
    else
      echo "  (model_final.pt not found under $OUTPUT_DIR — check the log above)"
    fi
  else
    run_dir="$(find_newest metrics.json)"
    banner "LOEO held-out results"
    if [[ -n "$run_dir" && -f "$run_dir/metrics.json" ]]; then
      echo "  Run dir: $run_dir"
      echo "${YELLOW}${BOLD}"
      "$PYTHON" - "$run_dir/metrics.json" <<'PY'
import json, sys
test = json.load(open(sys.argv[1])).get("test", {})
def show(label, key):
    m, s = test.get(key + "_mean"), test.get(key + "_std")
    if m is None:
        print(f"  {label:10s}:  (missing)")
    elif s is None:
        print(f"  {label:10s}:  {m:.4f}")
    else:
        print(f"  {label:10s}:  {m:.4f} ± {s:.4f}   (mean ± std over folds)")
show("ROC-AUC", "roc_auc")
show("PR-AUC",  "pr_auc")
show("F1",      "f1")
PY
      echo "${RESET}"
      echo "  Full metrics: $run_dir/metrics.json"
    else
      echo "  (metrics.json not found under $OUTPUT_DIR — check the log above)"
    fi
  fi
done

# ===========================================================================
# Post-training - optionally run inference videos on another dataset
# ===========================================================================
banner "Evaluate the trained model on a dataset (inference videos)?"
if yesno "Generate inference videos with the trained model?" N; then
  # Suggest a checkpoint: prefer the model trained this session, else the newest
  # model_final.pt on disk. Offer it with a yes/no so accepting needs no typing.
  SUGGESTED="$LAST_CKPT"; SUG_LABEL="just-trained model"
  if [[ -z "$SUGGESTED" ]]; then
    SUGGESTED="$(find "$OUTPUT_DIR" -maxdepth 2 -name model_final.pt -printf '%T@ %p\n' 2>/dev/null \
                 | sort -rn | head -1 | cut -d' ' -f2-)"
    SUG_LABEL="newest model_final.pt on disk"
  fi
  CKPT=""
  if [[ -n "$SUGGESTED" ]]; then
    echo "  Suggested checkpoint ($SUG_LABEL):"
    echo "    $SUGGESTED"
    if yesno "Use this checkpoint for evaluation?" Y; then
      CKPT="$SUGGESTED"
    fi
  fi
  if [[ -z "$CKPT" ]]; then
    # Declined or none suggested: prompt for a path (suggestion prefilled).
    CKPT="$SUGGESTED"
    ask_var CKPT "checkpoint (.pt or run dir)"
  fi
  if [[ -z "$CKPT" || ! -e "$CKPT" ]]; then
    echo "  checkpoint not found: '${CKPT:-<empty>}' — skipping inference videos."
    exit 0
  fi

  echo
  echo "  Select the dataset(s) to run inference over (same list as before):"
  discover_datasets
  prompt_selection "inference selection"
  if (( ${#SEL_IDX[@]} == 0 )); then
    echo "  Nothing selected — done."
    exit 0
  fi

  # Videos go under each date's own videos/<tag>/ to avoid cross-date name clashes.
  VID_TAG="${VID_TAG:-$(basename "$CONFIG" .yaml)}"
  ask_var VID_TAG "output subfolder under <DATE>/videos/"

  [[ -f "$INFER_VIDEO_SCRIPT" ]] || echo "  WARNING: not found: $INFER_VIDEO_SCRIPT" >&2
  for i in "${SEL_IDX[@]}"; do
    date="${DATES[$i]}"; ds="${DATASET_DIRS[$i]}"
    outdir="$EPISODES_DIR/$date/videos/$VID_TAG"
    echo
    echo "  ${date}:  $ds"
    echo "    -> $outdir"
    mkdir -p -- "$outdir"
    ( cd "$PROJECT_ROOT" && \
      "$PYTHON" "$INFER_VIDEO_SCRIPT" \
        --checkpoint "$CKPT" \
        --input "$ds" \
        -o "$outdir" )
  done
  banner "Inference videos complete"
fi
