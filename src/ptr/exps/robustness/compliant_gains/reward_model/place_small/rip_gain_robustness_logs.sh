#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Download the robot logs of ONE compliant-gain setup and turn them into a merged dataset.
# Shared by every task (place_small, place_middle, place_large, ...) and every gain setup.
#
#   robot logs  --download-->  <reward_model>/<task>/<setup>/logs/
#   online pred --rsync----->  <reward_model>/<task>/<setup>/online_pre/<log name>.npz  (live classifier, per log)
#               --rip+merge->  <reward_model>/<task>/<setup>/merged/episode_NNN.npz  (+ merged/episodes.tsv)
#               --videos---->  <reward_model>/<task>/<setup>/videos/episode_NNN.mp4     (labeling videos)
#
# One robot log = one trial = one episode. The merged episodes are the dataset, and the online predictions
# (what the live classifier said during the trial, saved by collect_gain_robustness.py on the robot PC under
# the log's name) are fetched for the logs you downloaded: score_gain_robustness.py reads both to score and plot.
# merged/episodes.tsv links every merged episode to its log (name, absolute start time), which is how the
# score step finds the online prediction of an episode and lines it up in time. The raw per-timestep npz of the ripper are only a
# temporary staging folder (<setup>/.staging), checked against the merge and then removed; the logs stay,
# so everything can be regenerated. No manifest is needed anywhere.
#
# Usage (from anywhere, by the full path of this script):
#   bash <...>/reward_model/rip_gain_robustness_logs.sh SETUP [options]
#
#   SETUP = the gain setup the logs belong to, and the folder name: nominal, soft, stiff
#           (one folder = one dataset: every log you select is added to <task>/<setup>/merged).
#
# Like stages 1-3 (+ the merge of stage 4) of src/ptr/utils/assembly_reward_demo_preprocessing.sh: it shows
# the robot's logs of the date (numbered, with descriptions) and ASKS which to download.
#
# Options (ROBOT_USER, ARM_SIDE, LOG_SELECT, ZEBASE_ROOT, BAZEL, PYTHON, VIDEO_PYTHON also work as env vars):
#   --task NAME         task folder                          (default: place_small)
#   --robot NAME        robot to download from (hostname)    (default: tzkm0004)
#   --robot-user USER   robot SSH login                      (default: user)
#   --arm left|right    arm that performs the insertion      (default: right)
#   --date YYYY-MM-DD   date of the logs on the robot        (default: today)
#   --comment PATTERN   only list logs whose description matches (grep)   (default: all logs of the date)
#   --select SEL        logs to download: "all" or e.g. "1,3-4"           (default: ask after the numbered list)
#   --data-root DIR     use DIR instead of <reward_model>/<task>/<setup> (e.g. a NAS path)
#   --robot-ptr DIR     the ptr checkout on the robot PC, where collect_gain_robustness.py saved the online
#                       predictions (path relative to its home, or absolute)   (default: code/ptr; env ROBOT_PTR)
#   --no-online         skip the online-prediction stage
#   --no-keep-tail      do not pass --keep_tail to the ripper
#   --skip-download     use the logs already in the logs folder
#   --no-videos         do not make the labeling videos. By DEFAULT they are made (like stage 6 of the assembly
#                       script): one episode_NNN.mp4 per merged episode that has none yet, in <setup>/videos/. The
#                       border is green where you held SPACE (labelled success) and red elsewhere; the panel shows
#                       force and velocity. Also runs with --skip-download, for data that is already there.
#   --fps N             frame rate of the videos                          (default: 5)
#   --score             run score_gain_robustness.py on the result when done
#   --dry-run           print what would run, change nothing
#   -h, --help          this text
#
# Logs already ripped into this setup are remembered (<setup>/.ripped_logsets) and skipped, so running the
# script again only adds NEW logs. Needs: ssh access to the robot, the mmt_zebase checkout (ZEBASE_ROOT,
# auto-detected) and bazelisk.
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REWARD_MODEL_DIR="$SCRIPT_DIR"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../../.." && pwd)"
UTILS_DIR="$REPO_ROOT/src/ptr/utils"
SHOW_SCRIPT="$UTILS_DIR/show_log_list.sh"
DOWNLOAD_SCRIPT="$UTILS_DIR/download_logs_from_robot.sh"
SCORE_SCRIPT="$REWARD_MODEL_DIR/score_gain_robustness.py"

usage() { sed -n '/^# Download the robot logs/,/^# ====/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' | sed '$d'; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------- arguments
SETUP=""; TASK="place_small"; DATA_ROOT=""; DATA_ROOT_GIVEN=0
ROBOT="${ROBOT:-tzkm0004}"
ROBOT_USER="${ROBOT_USER:-user}"
ARM_SIDE="${ARM_SIDE:-right}"
DATE_USED="$(date +%F)"
COMMENT=""                     # only --comment sets it (an exported COMMENT from another script is ignored)
LOG_SELECT="${LOG_SELECT:-}"
KEEP_TAIL=1; SKIP_DOWNLOAD=0; DO_SCORE=0; DRY_RUN=0; DO_VIDEOS=1; FPS=5; DO_ONLINE=1
ROBOT_PTR="${ROBOT_PTR:-code/ptr}"

while (( $# )); do
  case "$1" in
    --task)           TASK="${2:?--task needs a name}"; shift 2 ;;
    --setup)          SETUP="${2:?--setup needs a name}"; shift 2 ;;
    --data-root)      DATA_ROOT="${2:?--data-root needs a folder}"; DATA_ROOT_GIVEN=1; shift 2 ;;
    --robot|--robot-host) ROBOT="${2:?--robot needs a robot name}"; shift 2 ;;
    --robot-user)     ROBOT_USER="${2:?}"; shift 2 ;;
    --arm)            ARM_SIDE="${2:?}"; shift 2 ;;
    --date)           DATE_USED="${2:?--date needs YYYY-MM-DD}"; shift 2 ;;
    --comment)        COMMENT="${2-}"; shift 2 ;;
    --select)         LOG_SELECT="${2:?}"; shift 2 ;;
    --robot-ptr)      ROBOT_PTR="${2:?--robot-ptr needs the ptr folder on the robot PC}"; shift 2 ;;
    --no-online)      DO_ONLINE=0; shift ;;
    --no-keep-tail)   KEEP_TAIL=0; shift ;;
    --skip-download)  SKIP_DOWNLOAD=1; shift ;;
    --videos)         DO_VIDEOS=1; shift ;;       # (already the default)
    --no-videos)      DO_VIDEOS=0; shift ;;
    --fps)            FPS="${2:?--fps needs a number}"; shift 2 ;;
    --score)          DO_SCORE=1; shift ;;
    --dry-run)        DRY_RUN=1; shift ;;
    -h|--help)        usage; exit 0 ;;
    -*) die "unknown option: $1 (try --help)" ;;
    *)  [[ -z "$SETUP" ]] || die "more than one setup given ('$SETUP', '$1')"; SETUP="$1"; shift ;;
  esac
done
[[ -n "$SETUP" ]] || { usage >&2; die "the gain setup name is required, e.g.: rip_gain_robustness_logs.sh nominal"; }
[[ "$SETUP" =~ ^[A-Za-z0-9._-]+$ ]] || die "setup name '$SETUP': use letters, digits, '.', '_' or '-' only"
[[ "$TASK" =~ ^[A-Za-z0-9._-]+$ ]]  || die "task name '$TASK': use letters, digits, '.', '_' or '-' only"
[[ "$ARM_SIDE" == "left" || "$ARM_SIDE" == "right" ]] || die "--arm must be left or right"

# ---------------------------------------------------------------- directories
DATA_ROOT="${DATA_ROOT:-$REWARD_MODEL_DIR/$TASK/$SETUP}"
LOGS_DIR="$DATA_ROOT/logs"                    # downloaded robot logsets
MERGED_DIR="$DATA_ROOT/merged"                # the dataset: episode_NNN.npz (+ episodes.tsv)
ONLINE_DIR="$DATA_ROOT/online_pre"            # the live classifier's prediction per log: <log name>.npz
VIDEOS_DIR="$DATA_ROOT/videos"                # labeling videos: episode_NNN.mp4
STAGING_DIR="$DATA_ROOT/.staging"             # temporary per-timestep npz of the ripper (removed after the merge)
LEDGER="$DATA_ROOT/.ripped_logsets"           # basenames of logsets already ripped into this dataset

# ---------------------------------------------------------------- tools
PYTHON="${PYTHON:-python3}"
ZEBASE_ROOT="${ZEBASE_ROOT:-$HOME/dev/mmt/mmt_zebase}"
if [[ ! -d "$ZEBASE_ROOT" ]]; then
  for candidate in "$HOME/Documents/mmt_zebase" "$HOME/mmt_zebase"; do
    [[ -d "$candidate" ]] && { ZEBASE_ROOT="$candidate"; break; }
  done
fi
BAZEL="${BAZEL:-}"
if [[ -z "$BAZEL" ]]; then
  if command -v bazelisk >/dev/null 2>&1; then BAZEL="bazelisk"
  elif [[ -x "$HOME/bazelisk-linux-amd64" ]]; then BAZEL="$HOME/bazelisk-linux-amd64"
  else BAZEL="bazel"; fi
fi
RIPPER_LABEL="//mmt/zebase/rippers:insertion_detection_behavior_npz_ripper"
MERGE_SCRIPT="$ZEBASE_ROOT/mmt/zebase/rippers/merge_timesteps_to_episode.py"
VIDEO_SCRIPT="$REPO_ROOT/src/ptr/rewards/place/generate_episode_videos.py"
# python for the videos (needs OpenCV + ffmpeg): the repo's uv environment unless VIDEO_PYTHON names another python
if [[ -n "${VIDEO_PYTHON:-}" ]]; then VIDEO_CMD=("$VIDEO_PYTHON"); else VIDEO_CMD=(uv run --project "$REPO_ROOT" python); fi
RIPPER_EXTRA_ARGS=()
(( KEEP_TAIL )) && RIPPER_EXTRA_ARGS+=(--keep_tail)

banner() { echo; echo "════════════════════════════════════════════════════════════════"; echo "  $1"; echo "════════════════════════════════════════════════════════════════"; }

banner "Gain-robustness dataset: $TASK / $SETUP"
cat <<EOF
  robot           : $ROBOT_USER@$ROBOT      arm: $ARM_SIDE      date: $DATE_USED
  log filter      : '${COMMENT}' (blank = every log of the date)     select: ${LOG_SELECT:-<ask after the numbered list>}
  logs            : $LOGS_DIR
  online pred.    : $ONLINE_DIR      (rsync from $ROBOT_USER@$ROBOT:$ROBOT_PTR/... when --no-online is not given)
  merged dataset  : $MERGED_DIR      (staging, removed afterwards: $STAGING_DIR)
  ripper          : $RIPPER_LABEL ${RIPPER_EXTRA_ARGS[*]:-}      (bazel: $BAZEL, in $ZEBASE_ROOT)
EOF
[[ -f "$SHOW_SCRIPT" ]]     || die "missing $SHOW_SCRIPT"
[[ -f "$DOWNLOAD_SCRIPT" ]] || die "missing $DOWNLOAD_SCRIPT"
[[ -d "$ZEBASE_ROOT" ]]     || die "mmt_zebase checkout not found (set ZEBASE_ROOT)"
[[ -f "$MERGE_SCRIPT" ]]    || die "missing $MERGE_SCRIPT"
if (( DRY_RUN )); then echo "  (dry run: nothing below is executed)"; fi

run() { if (( DRY_RUN )); then printf '  [dry-run]'; printf ' %q' "$@"; echo; else "$@"; fi; }

# Next free episode number: one past the highest id in the merged folder (episode_NNN.npz) and, when a
# floor is given, in the staging folder (epNNNN_tTTTT.npz).
next_episode_num() {   # $1 = staging dir (optional), $2 = floor
  local max=$(( ${2:-0} - 1 )) n f
  shopt -s nullglob
  for f in "$MERGED_DIR"/episode_[0-9][0-9][0-9].npz; do
    n=$(basename "$f" .npz); n="${n#episode_}"; n=$((10#$n)); (( n > max )) && max=$n
  done
  if [[ -n "${1:-}" ]]; then
    for f in "$1"/ep[0-9][0-9][0-9][0-9]_t*.npz; do
      n=$(basename "$f"); n="${n#ep}"; n="${n%%_*}"; n=$((10#$n)); (( n > max )) && max=$n
    done
  fi
  shopt -u nullglob
  echo $((max + 1))
}

# ---------------------------------------------------------------- 1 + 2: show + download (you choose the logs)
if (( ! SKIP_DOWNLOAD )); then
  banner "1/4  Logs on the robot (date $DATE_USED, filter: '${COMMENT}')"
  run env ROBOT_USER="$ROBOT_USER" bash "$SHOW_SCRIPT" "$ROBOT" "$DATE_USED" "$COMMENT" || \
    echo "  (show_log_list.sh returned non-zero; continuing)"
  banner "2/4  Download -> $LOGS_DIR"
  run mkdir -p -- "$LOGS_DIR"
  run env ROBOT_USER="$ROBOT_USER" ZEBASE_ROOT="$ZEBASE_ROOT" LOG_SELECT="$LOG_SELECT" BAZEL="$BAZEL" \
      bash "$DOWNLOAD_SCRIPT" "$ROBOT" "$DATE_USED" "$COMMENT" "$LOGS_DIR"
fi

# ---------------------------------------------------------------- 3: online predictions of the downloaded logs (rsync)
# A separate stage after the download: for every log in the logs folder, fetch <log name>.npz from the robot PC's
# online_pre folder (written there by collect_gain_robustness.py) into the same folder here.
if (( DO_ONLINE )); then
  banner "3/4  Online predictions -> $ONLINE_DIR"
  REMOTE_HOST="$ROBOT"; [[ "$REMOTE_HOST" == *.* ]] || REMOTE_HOST="$ROBOT.local"
  REMOTE_DIR="$ROBOT_PTR/src/ptr/exps/robustness/compliant_gains/reward_model/$TASK/$SETUP/online_pre"
  shopt -s nullglob
  downloaded=( "$LOGS_DIR"/*.logset )
  shopt -u nullglob
  wanted=()
  for logset in "${downloaded[@]}"; do
    stem="$(basename "$logset")"; stem="${stem%.mmt.logset}"
    [[ -f "$ONLINE_DIR/$stem.npz" ]] || wanted+=( "$stem.npz" )
  done
  if (( ${#downloaded[@]} == 0 )); then
    echo "  (no downloaded logs: nothing to fetch)"
  elif (( ${#wanted[@]} == 0 )); then
    echo "  (all ${#downloaded[@]} downloaded log(s) already have their online prediction)"
  else
    echo "  ${#wanted[@]} of ${#downloaded[@]} log(s) need their online prediction: from $ROBOT_USER@$REMOTE_HOST:$REMOTE_DIR/"
    command -v rsync >/dev/null || die "rsync is not installed"
    run mkdir -p -- "$ONLINE_DIR"
    if (( DRY_RUN )); then
      printf '  [dry-run] rsync -av --files-from=<%s names> %s %s\n' "${#wanted[@]}" "$ROBOT_USER@$REMOTE_HOST:$REMOTE_DIR/" "$ONLINE_DIR/"
    else
      list="$(mktemp)"; printf '%s\n' "${wanted[@]}" > "$list"
      rsync -av --files-from="$list" "$ROBOT_USER@$REMOTE_HOST:$REMOTE_DIR/" "$ONLINE_DIR/" 2>&1 | grep -vE "^(sending|receiving) incremental|^$|^sent |^total size" || true
      rm -f "$list"
      missing=(); for f in "${wanted[@]}"; do [[ -f "$ONLINE_DIR/$f" ]] || missing+=( "$f" ); done
      echo "  fetched $(( ${#wanted[@]} - ${#missing[@]} )) of ${#wanted[@]}"
      if (( ${#missing[@]} > 0 )); then
        echo "  [warn] no online prediction on the robot PC (in $REMOTE_DIR) for:"
        printf '           %s\n' "${missing[@]}"
        echo "         (those trials were not recorded by the current collect script, or the file was saved under another"
        echo "          name; check --robot-ptr and the robot's online_pre folder). Their episodes are scored without a prediction."
      fi
    fi
  fi
fi

# ---------------------------------------------------------------- 4: rip (new logs only) -> merge -> verify
banner "4/4  Rip + merge -> $MERGED_DIR"
shopt -s nullglob
logsets=( "$LOGS_DIR"/*.logset )
shopt -u nullglob
todo=()
for logset in "${logsets[@]}"; do
  if [[ -f "$LEDGER" ]] && grep -qxF -- "$(basename "$logset")" "$LEDGER"; then continue; fi
  todo+=( "$logset" )
done

if (( DRY_RUN )); then
  echo "  [dry-run] would rip ${#todo[@]} new log(s) of ${#logsets[@]} found in $LOGS_DIR into $STAGING_DIR, merge them into $MERGED_DIR (episodes numbered from the next free one), check the merge, then remove the staging folder"
else
  (( ${#logsets[@]} > 0 )) || die "no *.logset in $LOGS_DIR: nothing was downloaded. Check --date (the logs' date), --robot and your selection."
  echo "  ${#logsets[@]} log(s) in the folder, $(( ${#logsets[@]} - ${#todo[@]} )) already in the dataset, ${#todo[@]} new"
  if (( ${#todo[@]} > 0 )); then
    rm -rf -- "$STAGING_DIR"; mkdir -p -- "$STAGING_DIR" "$MERGED_DIR"
    trap 'rm -rf -- "$STAGING_DIR"' EXIT          # the staging folder never outlives this script
    start_ep=$(next_episode_num "" 0)
    ep=$start_ep
    for logset in "${todo[@]}"; do
      data_log="${logset%.logset}"
      echo "  -> $(basename "$data_log")  (starting_episode=$ep)"
      first_ep=$ep
      ( cd "$ZEBASE_ROOT" && "$BAZEL" run "$RIPPER_LABEL" -- \
          --output_dir "$STAGING_DIR" --arm_side "$ARM_SIDE" --starting_episode "$ep" \
          ${RIPPER_EXTRA_ARGS[@]+"${RIPPER_EXTRA_ARGS[@]}"} "$data_log" )
      ep=$(next_episode_num "$STAGING_DIR" "$start_ep")
      # which merged episodes this log produced (log name = e.g. log_2026-10-06-16-27-56)
      printf '%s\t%s\t%s\n' "$(basename "$data_log" .mmt)" "$first_ep" "$((ep - 1))" >> "$STAGING_DIR/map.tsv"
    done
    compgen -G "$STAGING_DIR/ep*_t*.npz" >/dev/null || \
      die "the ripper produced no steps. Check --arm and that the gripper reads closed (< 0.1) during the trials."

    echo "  merging ..."
    if ! "$PYTHON" "$MERGE_SCRIPT" "$STAGING_DIR" --output "$MERGED_DIR" >/dev/null; then
      # the merge may have written some of the new episodes before it failed: remove them again
      shopt -s nullglob
      for f in "$MERGED_DIR"/episode_[0-9][0-9][0-9].npz; do
        n=$(basename "$f" .npz); n=$((10#${n#episode_})); (( n >= start_ep )) && rm -f -- "$f"
      done
      shopt -u nullglob
      die "the merge failed (see above); the new episodes were removed and the logs were NOT marked as done, so rerunning is safe."
    fi

    # Check every new episode: merged length == number of ripped steps. On any problem remove the NEW
    # merged episodes again (so the dataset never holds a half-result) and fail.
    "$PYTHON" - "$STAGING_DIR" "$MERGED_DIR" "$start_ep" <<'PYEOF' || die "the merged data does not match the ripped steps; the new episodes were removed and the logs were NOT marked as done, so rerunning is safe."
import glob, os, re, sys
import numpy as np
staging, merged, start = sys.argv[1], sys.argv[2], int(sys.argv[3])
log_of = {}                                   # episode id -> log name, from the rip loop
map_path = os.path.join(staging, "map.tsv")
if os.path.exists(map_path):
    for line in open(map_path):
        stem, first, last = line.rstrip("\n").split("\t")
        for i in range(int(first), int(last) + 1):
            log_of[i] = stem
rows = []
ids = sorted({int(re.match(r"ep(\d+)_t", os.path.basename(f)).group(1))
              for f in glob.glob(os.path.join(staging, "ep*_t*.npz"))})
bad, total_steps = [], 0
for i in ids:
    n_steps = len(glob.glob(os.path.join(staging, f"ep{i:04d}_t*.npz")))
    path = os.path.join(merged, f"episode_{i:03d}.npz")
    if not os.path.exists(path):
        bad.append(f"episode {i}: no merged file"); continue
    t = int(np.load(path)["success"].shape[0])
    first_step = sorted(glob.glob(os.path.join(staging, f"ep{i:04d}_t*.npz")))[0]
    start_ns = int(np.load(first_step)["timestamp"].reshape(-1)[0])     # absolute robot-clock time of the 1st step
    rows.append((i, log_of.get(i, ""), start_ns, t))
    total_steps += t
    print(f"    episode_{i:03d}: {t} steps  ({n_steps} ripped)")
    if t != n_steps:
        bad.append(f"episode {i}: merged {t} steps vs {n_steps} ripped")
if bad:
    for b in bad: print("  PROBLEM:", b, file=sys.stderr)
    for i in ids:
        p = os.path.join(merged, f"episode_{i:03d}.npz")
        if i >= start and os.path.exists(p): os.remove(p)
    sys.exit(1)
index = os.path.join(merged, "episodes.tsv")
new_file = not os.path.exists(index)
with open(index, "a") as fh:
    if new_file:
        fh.write("episode\tlog\tstart_ns\tsteps\n")
    for i, stem, start_ns, t in rows:
        fh.write(f"{i}\t{stem}\t{start_ns}\t{t}\n")
print(f"  OK: {len(ids)} new episode(s), {total_steps} steps; index: {index}")
PYEOF
    for logset in "${todo[@]}"; do basename "$logset" >> "$LEDGER"; done    # remembered only after the check passed
    n_new_eps=$(compgen -G "$MERGED_DIR/episode_*.npz" | wc -l)
    echo "  ripped ${#todo[@]} new log(s). The merged dataset now holds $n_new_eps episode(s)."
    n_added=$(( $(next_episode_num "" 0) - start_ep ))
    if (( n_added != ${#todo[@]} )); then
      echo "  [warn] ${#todo[@]} new log(s) gave $n_added new episode(s). One trial = one log = one episode only if the"
      echo "         gripper stayed closed for the whole log; a trial whose gripper opened splits into more or fewer episodes."
    fi
  else
    echo "  (nothing new to rip: every log in the folder is already in the dataset)"
  fi
fi

# ---------------------------------------------------------------- labeling videos (optional)
if (( DO_VIDEOS )); then
  banner "Labeling videos -> $VIDEOS_DIR"
  [[ -f "$VIDEO_SCRIPT" ]] || die "missing $VIDEO_SCRIPT"
  shopt -s nullglob
  episodes=( "$MERGED_DIR"/episode_[0-9][0-9][0-9].npz )
  shopt -u nullglob
  (( ${#episodes[@]} > 0 )) || die "no merged episodes in $MERGED_DIR: nothing to make videos from."
  need_video=()
  for f in "${episodes[@]}"; do
    [[ -f "$VIDEOS_DIR/$(basename "$f" .npz).mp4" ]] || need_video+=( "$f" )
  done
  if (( ${#need_video[@]} == 0 )); then
    echo "  (all ${#episodes[@]} episode(s) already have a video in $VIDEOS_DIR)"
  else
    echo "  ${#need_video[@]} of ${#episodes[@]} episode(s) need a video (fps=$FPS)"
    run mkdir -p -- "$VIDEOS_DIR"
    if (( DRY_RUN )); then
      run "${VIDEO_CMD[@]}" "$VIDEO_SCRIPT" "${need_video[@]}" --output-dir "$VIDEOS_DIR" --fps "$FPS"
    else
      "${VIDEO_CMD[@]}" "$VIDEO_SCRIPT" "${need_video[@]}" --output-dir "$VIDEOS_DIR" --fps "$FPS" 2>&1 \
        | grep -E "Saved:|Complete|ERROR|WARNING|Traceback" || true
    fi
  fi
  echo "  videos: $VIDEOS_DIR"
fi

banner "Next"
SCORE_CMD=(uv run python "$SCORE_SCRIPT" "$SETUP" --task "$TASK")
if (( DATA_ROOT_GIVEN )); then SCORE_CMD+=(--data-root "$DATA_ROOT"); fi
printf '  score + plot:  '; printf '%q ' "${SCORE_CMD[@]}"; echo
if (( DO_SCORE )); then
  if (( DRY_RUN )); then echo "  [dry-run] would run the command above"; else ( cd "$REPO_ROOT" && "${SCORE_CMD[@]}" ); fi
fi
