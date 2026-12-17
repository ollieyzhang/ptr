#!/usr/bin/env bash
set -euo pipefail

# Use the car_assembly conda environment for the whole pipeline; deactivate on
# exit regardless of how the script ends (success, error, or an explicit quit).
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate car_assembly
trap 'conda deactivate' EXIT

# =============================================================================
# Interactive training / evaluation for the assembly-reward success classifier.
#
# Consumes the labeled clips produced by assembly_reward_demo_preprocessing.sh
# (<DATA_DIR>/episodes/<DATE>/dataset/*_clean_contact.npz) and drives
# rewards/place/insertion_gru.py -- a self-contained port of the converged
# StatefulGRU + wrench-encoder recipe with no libs/insertion_detection
# dependency (that recipe is now hardcoded, not YAML-configurable; see
# docs/reward_classifier_state_based.md).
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
#                  [3] EVALUATE a model  -> inference videos of a trained model over
#                                           any selected episodes folder, via
#                                           generate_inference_video.py. Lists each
#                                           date's dataset/ (labeled clips) AND raw/
#                                           (full recordings, e.g. an eval-only
#                                           folder like generalization_eval_demo).
#                  [q] quit
#   Evaluation is its own option now: it can be run on its own (no training first),
#   or repeated on different folders, without leaving the menu.
#
# Multiple DATEs for training: insertion_gru.py takes ONE --data_dir and globs
# *.npz non-recursively, so when >1 date is selected we stage a directory of
# symlinks named <DATE>_<clip>.npz (keeps LOEO episode groups distinct across dates).
#
# Environment overrides (all optional):
#   PYTHON       python launcher                       (default python3)
#   DATA_DIR     per-object data root                  (default: last used, else <repo>/data/place_small)
#   OUTPUT_DIR   run/output dir                        (default <DATA_DIR>/runs)
#   SEG_GLOB     clip glob within each dataset/ folder (default *_clean_contact.npz)
#   VID_TAG      subfolder under <DATE>/videos/ for inference videos (default: fixed tag)
#   USE_POSE     1 (default) = also train on the gripper-tip pose relative to the EEF-target
#                (jig) frame, built from each clip's mobile-base calibration Δ (needs clips
#                recorded with a valid calibration; others make the run fail). 0 = twist +
#                wrench only. Editable in the preamble.
#   TASK         place_small | place_middle | place_large -- which task's
#                demonstrated_chassis_t_eef_target the pose uses (default: from the DATA_DIR
#                folder name, e.g. data/place_middle -> place_middle).
# =============================================================================

# ---------------------------------------------------------------------------
# Locations (this script lives in <repo>/src/ptr/utils)
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="${PYTHON:-python3}"

# Place-task artifacts are isolated per object under data/place_<size>/
# (place_small, place_large, ...). Editable in the preamble; DATA_DIR env also works.
# Precedence: DATA_DIR env > the dir used last run (if it still exists) > place_small.
LAST_DATA_DIR_FILE="${XDG_STATE_HOME:-$HOME/.local/state}/ptr/last_place_data_dir"
DATA_DIR_NOTE=""
if [[ -z "${DATA_DIR:-}" && -f "$LAST_DATA_DIR_FILE" ]]; then
  last_data_dir="$(<"$LAST_DATA_DIR_FILE")"
  if [[ -d "$last_data_dir" ]]; then
    DATA_DIR="$last_data_dir"; DATA_DIR_NOTE="   (remembered from last run)"
  fi
fi
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/place_small}"
save_last_data_dir() {  # remember the chosen data dir for the next run
  mkdir -p -- "$(dirname -- "$LAST_DATA_DIR_FILE")" 2>/dev/null || return 0
  printf '%s\n' "$DATA_DIR" > "$LAST_DATA_DIR_FILE" 2>/dev/null || true
}
PLACE_DIR="$PROJECT_ROOT/src/ptr/rewards/place"
TRAIN_SCRIPT="$PLACE_DIR/insertion_gru.py"
INFER_VIDEO_SCRIPT="$PLACE_DIR/generate_inference_video.py"

# ---------------------------------------------------------------------------
# Keys (defaults; edited interactively)
# ---------------------------------------------------------------------------
OUTPUT_DIR_OVERRIDE="${OUTPUT_DIR:-}"   # so a DATA_DIR edit can re-derive the default
recompute_dirs() {
  EPISODES_DIR="$DATA_DIR/episodes"
  OUTPUT_DIR="${OUTPUT_DIR_OVERRIDE:-$DATA_DIR/runs}"
  # Where symlink dirs are staged when combining multiple dates. Kept OUT of
  # OUTPUT_DIR so the "newest run" lookup after a check run stays unambiguous.
  STAGE_ROOT="$DATA_DIR/_staged_datasets"
}
recompute_dirs
SEG_GLOB="${SEG_GLOB:-*_clean_contact.npz}"
VID_TAG="${VID_TAG:-}"
USE_POSE="${USE_POSE:-1}"
TASK="${TASK:-}"
derive_task() {  # TASK from the DATA_DIR folder name unless set explicitly
  if [[ -z "$TASK" ]]; then
    case "$(basename -- "$DATA_DIR")" in
      place_small|place_middle|place_large) TASK_AUTO="$(basename -- "$DATA_DIR")" ;;
      *) TASK_AUTO="" ;;
    esac
  else
    TASK_AUTO="$TASK"
  fi
}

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

ask_var() {  # $1 = var name, $2 = label  (current value pre-filled; Tab completes paths)
  local cur="${!1}" reply
  if [[ -t 0 ]]; then
    # readline: edit the pre-filled value in place; Enter keeps it, clearing it blanks it.
    read -e -r -i "$cur" -p "    ${2}: " reply
    printf -v "$1" '%s' "$reply"
  else
    read -r -p "    ${2} [${cur}]: " reply
    # `if`, not "[[ -n ]] && printf": under set -e the latter aborts the script on blank input.
    if [[ -n "$reply" ]]; then printf -v "$1" '%s' "$reply"; fi
  fi
}

yesno() {  # $1 = prompt, $2 = default (Y/N) -> return 0 = yes
  local reply def="${2:-N}" hint
  [[ "$def" == "Y" ]] && hint="[Y/n]" || hint="[y/N]"
  read -r -p "  ${1} ${hint}: " reply
  reply="${reply:-$def}"
  case "$reply" in y|Y) return 0 ;; *) return 1 ;; esac
}

# Parameters editable at the current stage, as "VAR|label" entries. Set it right
# before gate / maybe_edit; pressing `e` there edits ONLY the entries you name, so
# nothing has to be re-typed just to keep a value.
EDIT_SPEC=()

edit_params() {  # edit chosen EDIT_SPEC entries; blank line = done
  local reply entry var label i idx val
  while true; do
    echo "    Parameters:"
    i=1
    for entry in "${EDIT_SPEC[@]}"; do
      var="${entry%%|*}"; label="${entry#*|}"
      printf "      [%d] %-40s %s\n" "$i" "$label" "${!var:-<blank>}"
      i=$((i + 1))
    done
    local prompt="    change: 'N value', 'N=value', 'VAR=value', or 'N' to be asked; Tab completes paths (blank = done): "
    if [[ -t 0 ]]; then read -e -r -p "$prompt" reply; else read -r -p "$prompt" reply; fi
    [[ -z "$reply" ]] && return 0
    var=""; val=""
    if [[ "$reply" =~ ^([0-9]+)$ ]]; then
      idx="${BASH_REMATCH[1]}"
      entry="${EDIT_SPEC[$((idx - 1))]:-}"
      if (( idx >= 1 )) && [[ -n "$entry" ]]; then ask_var "${entry%%|*}" "${entry#*|}"; continue; fi
    elif [[ "$reply" =~ ^([0-9]+)([[:space:]]*=[[:space:]]*|[[:space:]]+)(.*)$ ]]; then
      idx="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[3]}"
      entry="${EDIT_SPEC[$((idx - 1))]:-}"
      if (( idx >= 1 )) && [[ -n "$entry" ]]; then var="${entry%%|*}"; fi
    elif [[ "$reply" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
      for entry in "${EDIT_SPEC[@]}"; do
        if [[ "${entry%%|*}" == "${BASH_REMATCH[1]}" ]]; then var="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"; fi
      done
    fi
    if [[ -z "$var" ]]; then
      echo "    (not understood, or not editable at this stage)"
      continue
    fi
    if [[ "$val" == "~"* ]]; then val="$HOME${val#\~}"; fi
    printf -v "$var" '%s' "$val"
  done
}

maybe_edit() {  # optional edit of EDIT_SPEC before moving on (no run/skip choice)
  local reply
  read -r -p "  -> [Enter]=continue  e=edit: " reply
  case "$reply" in e|E) edit_params ;; esac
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
DATES=(); DATASET_DIRS=(); CLIP_COUNTS=(); DATASET_DETAILS=()
discover_datasets() {
  DATES=(); DATASET_DIRS=(); CLIP_COUNTS=(); DATASET_DETAILS=()
  shopt -s nullglob
  for d in "$EPISODES_DIR"/*/; do
    local name ds n
    name="$(basename "$d")"
    ds="$d/dataset"
    [[ -d "$ds" ]] || continue
    n="$(count_clips "$ds")"
    (( n > 0 )) || continue
    DATES+=( "$name" ); DATASET_DIRS+=( "$ds" ); CLIP_COUNTS+=( "$n" )
    DATASET_DETAILS+=( "$n clips" )
  done
  shopt -u nullglob
}

# Everything a trained model can be evaluated on: per date folder, its dataset/
# (labeled *_clean_contact clips) AND its raw/ (full merged episode_*.npz recordings,
# e.g. an eval-only folder such as generalization_eval_demo that was never clipped).
# Fills EV_NAMES / EV_DETAILS (shown), EV_DIRS (--input), EV_ROOT (the date folder) and
# EV_SUFFIX ("" for dataset, "_raw" for raw) -- the videos go to
# <EV_ROOT>/videos/<VID_TAG><EV_SUFFIX>, built at run time since VID_TAG is editable.
EV_NAMES=(); EV_DIRS=(); EV_DETAILS=(); EV_ROOT=(); EV_SUFFIX=()
discover_eval_sources() {
  EV_NAMES=(); EV_DIRS=(); EV_DETAILS=(); EV_ROOT=(); EV_SUFFIX=()
  local d name kind dir tag files n size
  shopt -s nullglob
  for d in "$EPISODES_DIR"/*/; do
    name="$(basename "$d")"
    for kind in dataset raw; do
      dir="${d%/}/$kind"
      [[ -d "$dir" ]] || continue
      if [[ "$kind" == "dataset" ]]; then files=( "$dir"/$SEG_GLOB ); tag=""
      else files=( "$dir"/episode_*.npz ); tag="_raw"; fi
      n=${#files[@]}
      (( n > 0 )) || continue
      size="$(du -shc -- "${files[@]}" 2>/dev/null | tail -1 | cut -f1)"
      EV_NAMES+=( "$name [$kind]" ); EV_DIRS+=( "$dir" )
      EV_DETAILS+=( "$n file(s), $size" )
      EV_ROOT+=( "${d%/}" ); EV_SUFFIX+=( "$tag" )
    done
  done
  shopt -u nullglob
}

# Reads a selection and sets the global SEL_IDX array. $1 = prompt label. Optional
# $2 / $3 = names of the arrays to list (defaults: DATES / DATASET_DETAILS).
SEL_IDX=()
prompt_selection() {
  local -n _names="${2:-DATES}" _details="${3:-DATASET_DETAILS}"
  local raw tok i
  echo "  Available (folder -> contents):"
  for i in "${!_names[@]}"; do
    printf "    [%d] %-40s %s\n" "$i" "${_names[$i]}" "${_details[$i]:-}"
  done
  echo
  read -r -p "  ${1:-selection} (e.g. '0 2' or '0,2', or 'all') [all]: " raw
  raw="${raw:-all}"
  SEL_IDX=()
  if [[ "$raw" == "all" ]]; then
    SEL_IDX=( "${!_names[@]}" )
  else
    for tok in ${raw//,/ }; do
      if [[ "$tok" =~ ^[0-9]+$ ]] && (( tok < ${#_names[@]} )); then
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
echo "  Train script : $TRAIN_SCRIPT   (fixed recipe -- see docs/reward_classifier_state_based.md)"
echo "  Data dir     : $DATA_DIR${DATA_DIR_NOTE}"
echo "  Output dir   : $OUTPUT_DIR"
derive_task
echo "  Use pose     : $USE_POSE   (1 = + EEF-target-frame pose via the clips' mobile-base calibration; 0 = twist + wrench only)"
echo "  Task         : ${TASK_AUTO:-<unknown: set TASK>}   (selects demonstrated_chassis_t_eef_target)"
[[ -f "$TRAIN_SCRIPT" ]] || echo "  WARNING: insertion_gru.py not found at $TRAIN_SCRIPT" >&2
EDIT_SPEC=( "DATA_DIR|data dir (data/place_small, place_large, ...)"
            "OUTPUT_DIR|output/run dir"
            "USE_POSE|use EEF-target-frame pose (1/0)"
            "TASK|task for the pose target (blank = from data dir)" )
old_output_dir="$OUTPUT_DIR"
maybe_edit
# An explicitly edited OUTPUT_DIR sticks; otherwise it follows DATA_DIR.
if [[ "$OUTPUT_DIR" != "$old_output_dir" ]]; then OUTPUT_DIR_OVERRIDE="$OUTPUT_DIR"; fi
recompute_dirs
derive_task
save_last_data_dir
echo "  Episodes from: $EPISODES_DIR"

discover_datasets
discover_eval_sources
if (( ${#DATES[@]} == 0 && ${#EV_DIRS[@]} == 0 )); then
  echo "  No dataset/ (${SEG_GLOB}) or raw/ (episode_*.npz) folders found under $EPISODES_DIR"
  echo "  Run assembly_reward_demo_preprocessing.sh (stages 4-5) first."
  exit 1
fi
if (( ${#DATES[@]} == 0 )); then
  echo "  (no labeled dataset/ clips under $EPISODES_DIR: training is unavailable, evaluation still works)"
fi

# ===========================================================================
# Evaluation - run a trained model over episodes (inference videos). A function so
# the menu below can call it on its own, as often as wanted, with or without
# training first.
# ===========================================================================
run_evaluation() {
  banner "Evaluate a trained model (inference videos)"
  # Suggest a checkpoint: prefer the model trained this session, else the newest
  # model_final.pt on disk. Offer it with a yes/no so accepting needs no typing.
  local suggested="$LAST_CKPT" sug_label="just-trained model" ckpt=""
  if [[ -z "$suggested" ]]; then
    suggested="$(find "$OUTPUT_DIR" -maxdepth 2 -name model_final.pt -printf '%T@ %p\n' 2>/dev/null \
                 | sort -rn | head -1 | cut -d' ' -f2-)"
    sug_label="newest model_final.pt under $OUTPUT_DIR"
  fi
  if [[ -n "$suggested" ]]; then
    echo "  Suggested checkpoint ($sug_label):"
    echo "    $suggested"
    if yesno "Use this checkpoint for evaluation?" Y; then
      ckpt="$suggested"
    fi
  fi
  if [[ -z "$ckpt" ]]; then
    # Declined or none suggested: prompt for a path (suggestion prefilled).
    ckpt="$suggested"
    ask_var ckpt "checkpoint (.pt or run dir)"
  fi
  if [[ -z "$ckpt" || ! -e "$ckpt" ]]; then
    echo "  checkpoint not found: '${ckpt:-<empty>}' -- back to the menu."
    return 0
  fi

  discover_eval_sources   # re-scan: new folders may have appeared since start-up
  if (( ${#EV_DIRS[@]} == 0 )); then
    echo "  No dataset/ or raw/ episode folders under $EPISODES_DIR -- back to the menu."
    return 0
  fi
  echo
  echo "  Episodes to run the model on:  [dataset] = labeled clips,  [raw] = full recordings"
  echo "  (raw recordings can be large -- the whole RGB track is loaded per episode)"
  prompt_selection "inference selection" EV_NAMES EV_DETAILS
  if (( ${#SEL_IDX[@]} == 0 )); then
    echo "  Nothing selected -- back to the menu."
    return 0
  fi

  # Videos go under each folder's own videos/<tag>[_raw]/ to avoid name clashes.
  VID_TAG="${VID_TAG:-stateful_gru_wrench_enc}"
  echo "  Videos into  : <folder>/videos/$VID_TAG   (raw sources: ${VID_TAG}_raw)"
  EDIT_SPEC=( "VID_TAG|output subfolder under <folder>/videos/" )
  maybe_edit

  [[ -f "$INFER_VIDEO_SCRIPT" ]] || echo "  WARNING: not found: $INFER_VIDEO_SCRIPT" >&2
  local i outdir
  for i in "${SEL_IDX[@]}"; do
    outdir="${EV_ROOT[$i]}/videos/${VID_TAG}${EV_SUFFIX[$i]}"
    echo
    echo "  ${EV_NAMES[$i]}:  ${EV_DIRS[$i]}"
    echo "    -> $outdir"
    mkdir -p -- "$outdir"
    ( cd "$PROJECT_ROOT" && \
      "$PYTHON" "$INFER_VIDEO_SCRIPT" \
        --checkpoint "$ckpt" \
        --input "${EV_DIRS[$i]}" \
        -o "$outdir" ) || echo "  (inference failed for ${EV_NAMES[$i]}; continuing)"
  done
  banner "Inference videos complete"
}

# ===========================================================================
# Training - pick a mode FIRST (q = skip training entirely and go to eval).
# Dataset selection is deferred until the first time you actually train, and
# is then reused for the rest of the loop.
# ===========================================================================
DATA_DIR_ARG=""   # set lazily on the first training run
LAST_CKPT=""      # set to model_final.pt after a TRAIN FINAL run
while true; do
  banner "Menu · [1] check (LOEO)  [2] train-final  [3] evaluate a model  [q] quit"
  echo "  [1] CHECK            — LOEO cross-validation, prints ROC-AUC / PR-AUC / F1"
  echo "  [2] TRAIN FINAL      — one deployment model on all episodes (--train-final)"
  echo "  [3] EVALUATE a model — inference videos over dataset/ clips or raw/ recordings"
  echo "  [q] quit"
  read -r -p "  choice [1]: " MODE
  MODE="${MODE:-1}"
  case "$MODE" in
    1) MODE_NAME="check (LOEO)"; TRAIN_FINAL=0 ;;
    2) MODE_NAME="train-final";  TRAIN_FINAL=1 ;;
    3) run_evaluation; continue ;;
    q|Q) break ;;
    *) echo "  unrecognized choice '$MODE'"; continue ;;
  esac

  # Select the training dataset the first time we actually train; reuse after.
  if [[ -z "$DATA_DIR_ARG" ]]; then
    discover_datasets   # evaluation may have run first; refresh the clip list
    if (( ${#DATES[@]} == 0 )); then
      echo "  No labeled dataset/ clips under $EPISODES_DIR to train on -- back to the menu."
      continue
    fi
    banner "Select dataset(s) for training"
    prompt_selection "training selection"
    if (( ${#SEL_IDX[@]} == 0 )); then
      echo "  Nothing selected — back to menu."
      continue
    fi
    build_train_data_dir
  fi

  CMD=( "$PYTHON" "$TRAIN_SCRIPT"
        --data_dir "$DATA_DIR_ARG"
        --output_dir "$OUTPUT_DIR" )
  (( TRAIN_FINAL == 1 )) && CMD+=( --train-final )
  if [[ "$USE_POSE" == "1" ]]; then
    derive_task
    if [[ -z "$TASK_AUTO" ]]; then
      echo "  USE_POSE=1 needs a task (place_small/place_middle/place_large): set TASK or use a data/place_<size> dir." >&2
      continue
    fi
    CMD+=( --use-pose --task "$TASK_AUTO" )
  fi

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
