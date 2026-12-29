#!/usr/bin/env bash
#
# Batch benchmark: 4 models x 2 diarization orders x your own audio files.
#
#   scripts/benchmark.sh                          # every audio in cli/audiofiles/
#   scripts/benchmark.sh a.mp3 b.wav              # only these files
#   scripts/benchmark.sh --dry-run                # print the plan, run nothing
#   scripts/benchmark.sh --force                  # redo combos that already have a transcript
#   scripts/benchmark.sh --only parakeet-int8,whisper-small
#   scripts/benchmark.sh --since 20260101_000000  # ignore older transcripts
#
# Metrics need a reference: cli/groundtruth/<audio name>.txt and .rttm.
#
# Each model is launched from the conda env its pipeline family lives in, so the
# launcher and its worker subprocesses share one interpreter. Results land in
# Transcriptions/; the markdown tables are built at the end by
# cli/build_benchmark_table.py.
#
# Deliberately NOT `set -e`: one failed combo must not discard the hours of runs
# that already succeeded. Failures are collected and reported at the end.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || echo /opt/miniconda3)}"
LOG_DIR="$ROOT/logs/benchmark"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="$LOG_DIR/run_$STAMP.log"

# Stale ~/.venvs paths in a shell profile would make every run die in
# subprocess.run(). env_config.py finds the conda envs by name on its own.
unset FASTER_WHISPER_PYTHON_BIN PARAKEET_PYTHON_BIN WHISPER_PYTHON_BIN STABLE_WHISPER_PYTHON_BIN

# model:launcher-env — parakeet's pipeline runs in-process and must be launched
# from parakeettdt; the whisper family's workers live in whisper-clean.
MODELS=(
  "parakeet-int8:parakeettdt"
  "faster-whisper-de:fasterwhisper"
  "stable-whisper-small:whisper-clean"
  "whisper-small:whisper-clean"
)
AUDIO_DIR="$ROOT/cli/audiofiles"
EPISODES=()

# Only transcripts at or after this timestamp count as done and enter the table.
SINCE="00000000_000000"

FORCE=0; DRY=0; ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force)   FORCE=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --only)    ONLY="${2:-}"; shift 2 ;;
    --since)   SINCE="${2:-}"; shift 2 ;;
    -h|--help) sed -n '3,20p' "$0"; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) EPISODES+=("$1"); shift ;;
  esac
done

if [[ ${#EPISODES[@]} -eq 0 ]]; then
  for f in "$AUDIO_DIR"/*; do
    case "$f" in *.mp3|*.wav|*.m4a|*.flac|*.ogg) EPISODES+=("$f") ;; esac
  done
fi
[[ ${#EPISODES[@]} -eq 0 ]] && { echo "No audio: put files into cli/audiofiles/ or pass them as arguments." >&2; exit 2; }
for f in "${EPISODES[@]}"; do [[ -f "$f" ]] || { echo "Not found: $f" >&2; exit 2; }; done

if [[ -n "$ONLY" ]]; then
  filtered=()
  for entry in "${MODELS[@]}"; do
    [[ ",$ONLY," == *",${entry%%:*},"* ]] && filtered+=("$entry")
  done
  MODELS=("${filtered[@]}")
  [[ ${#MODELS[@]} -eq 0 ]] && { echo "--only matched no model" >&2; exit 2; }
fi

mkdir -p "$LOG_DIR"

# A combo counts as done when a transcript for that audio/model/order exists.
# Emotion suffix is part of the filename, so match with a glob.
already_done() {  # <audio_stem> <model> <order_token>
  local f ts
  for f in "$ROOT/Transcriptions/$1_$2_$3_"*.txt; do
    [[ -e "$f" ]] || continue
    ts="${f##*_}"; ts="${f%.txt}"; ts="${ts: -15}"   # trailing YYYYmmdd_HHMMSS
    [[ "$ts" > "$SINCE" || "$ts" == "$SINCE" ]] && return 0
  done
  return 1
}

total=$(( ${#MODELS[@]} * ${#EPISODES[@]} * 2 ))
idx=0; ran=0; skipped=0; failed=0
declare -a FAILURES=()

echo "=== Benchmark $STAMP ===" | tee "$RUN_LOG"
echo "Modelle:  ${#MODELS[@]}  Audios: ${#EPISODES[@]}  Kombinationen: $total" | tee -a "$RUN_LOG"
echo "Log:      $RUN_LOG" | tee -a "$RUN_LOG"
echo "Cutoff:   $SINCE (aeltere Transkripte zaehlen nicht als erledigt)" | tee -a "$RUN_LOG"
[[ $DRY   -eq 1 ]] && echo "MODUS:    DRY-RUN" | tee -a "$RUN_LOG"
echo | tee -a "$RUN_LOG"

t_all=$(date +%s)
for entry in "${MODELS[@]}"; do
  model="${entry%%:*}"; env_name="${entry##*:}"
  py="$CONDA_BASE/envs/$env_name/bin/python"
  if [[ ! -x "$py" ]]; then
    echo "!! Env '$env_name' fehlt ($py) — Modell $model wird uebersprungen" | tee -a "$RUN_LOG"
    for _ in $(seq 1 $(( ${#EPISODES[@]} * 2 ))); do idx=$((idx+1)); done
    failed=$((failed + ${#EPISODES[@]} * 2))
    FAILURES+=("$model (env $env_name fehlt)")
    continue
  fi

  for audio in "${EPISODES[@]}"; do
    stem="$(basename "$audio")"; stem="${stem%.*}"
    for mode in asrfirst diarizefirst; do
      idx=$((idx+1))
      flag=""; [[ "$mode" == "diarizefirst" ]] && flag="--diarize-first"
      label="[$idx/$total] $model / $mode / $stem"

      if [[ $FORCE -eq 0 ]] && already_done "$stem" "$model" "$mode"; then
        echo "SKIP  $label (Transkript vorhanden)" | tee -a "$RUN_LOG"
        skipped=$((skipped+1)); continue
      fi
      if [[ $DRY -eq 1 ]]; then
        echo "PLAN  $label  ->  $py cli/transcribe.py ... $flag" | tee -a "$RUN_LOG"
        continue
      fi

      echo "RUN   $label" | tee -a "$RUN_LOG"
      combo_log="$LOG_DIR/${stem}_${model}_${mode}_$STAMP.log"
      t0=$(date +%s)
      "$py" cli/transcribe.py "$audio" --model "$model" $flag > "$combo_log" 2>&1
      rc=$?
      dt=$(( $(date +%s) - t0 ))

      if [[ $rc -ne 0 ]]; then
        echo "FAIL  $label  (rc=$rc, ${dt}s) -> $combo_log" | tee -a "$RUN_LOG"
        tail -5 "$combo_log" | sed 's/^/      | /' | tee -a "$RUN_LOG"
        failed=$((failed+1)); FAILURES+=("$label (rc=$rc)")
      else
        rtf=$(grep -m1 'RTF:' "$combo_log" | sed 's/.*RTF: //')
        echo "OK    $label  (${dt}s, RTF ${rtf:-?})" | tee -a "$RUN_LOG"
        ran=$((ran+1))
      fi
    done
  done
done

echo | tee -a "$RUN_LOG"
echo "=== Fertig in $(( ($(date +%s) - t_all) / 60 )) min ===" | tee -a "$RUN_LOG"
echo "gelaufen: $ran   uebersprungen: $skipped   fehlgeschlagen: $failed" | tee -a "$RUN_LOG"
for f in "${FAILURES[@]:-}"; do [[ -n "$f" ]] && echo "  FAIL: $f" | tee -a "$RUN_LOG"; done

if [[ $DRY -eq 1 ]]; then exit 0; fi

echo | tee -a "$RUN_LOG"
echo "Baue Benchmark-Tabelle..." | tee -a "$RUN_LOG"
stems=()
for a in "${EPISODES[@]}"; do s="$(basename "$a")"; stems+=("${s%.*}"); done
python3 cli/build_benchmark_table.py --out "Benchmark_$STAMP.md" --after "$SINCE" \
    --audio "${stems[@]}" 2>&1 | tee -a "$RUN_LOG"

# A non-zero exit here means at least one combo is missing from the tables.
[[ $failed -eq 0 ]]
