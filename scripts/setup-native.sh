#!/usr/bin/env bash
#
# Native (non-Docker) setup for the ASR backends — one conda env per backend,
# matching the names that api/env_config.py auto-detects.
#
# Why: Docker Desktop on a Mac has no Metal/MPS access, so pyannote diarization
# runs CPU-only and is the bottleneck (~RTF 2.6). Running natively lets pyannote
# use Apple MPS (~2-4x faster on the diarization step). ASR itself runs the same
# either way; the whole win is in diarization.
#
# Three envs are set up:
#   parakeet       -> parakeettdt   (from requirements/locks/parakeettdt.txt)
#   faster-whisper -> fasterwhisper (from requirements/locks/fasterwhisper.txt)
#   whisper        -> whisper-clean (from requirements/whisper.txt) — this single
#       env serves BOTH the openai-whisper (segment-level) and the stable-whisper
#       pipelines.
#
# parakeet/faster-whisper install from exact frozen locks; whisper installs from
# the curated requirements/whisper.txt.
#
# Usage (from anywhere, after `git pull`):
#   bash scripts/setup-native.sh                     # all three
#   bash scripts/setup-native.sh faster-whisper      # just one
#   bash scripts/setup-native.sh parakeet whisper    # a subset
#
# Valid backends: parakeet  faster-whisper  whisper  (aliases: stable-whisper, whisper-clean)
# Deliberately bash-3.2 compatible (macOS default bash) — no associative arrays.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# backend -> "<conda-env> <python-version> <install-source>"
env_for() {
  case "$1" in
    parakeet)                             echo "parakeettdt 3.10 requirements/locks/parakeettdt.txt" ;;
    faster-whisper)                       echo "fasterwhisper 3.10 requirements/locks/fasterwhisper.txt" ;;
    whisper|stable-whisper|whisper-clean) echo "whisper-clean 3.10 requirements/whisper.txt" ;;
    # Modular emotion-recognition layer (optional, additive):
    emotion)                              echo "emotion 3.10 requirements/emotion.txt" ;;       # approaches 2 (text) + 3 (audio)
    sensevoice)                           echo "sensevoice 3.10 requirements/sensevoice.txt" ;; # approach 1 (multi-task ASR+SER)
    *)                                    echo "" ;;
  esac
}

BACKENDS=("$@")
if [ ${#BACKENDS[@]} -eq 0 ]; then
  # Default set: the ASR backends only. The emotion/sensevoice envs are opt-in
  # (request them explicitly: `bash scripts/setup-native.sh emotion sensevoice`).
  BACKENDS=(parakeet faster-whisper whisper)
fi

command -v conda >/dev/null 2>&1 || { echo "ERROR: conda not found on PATH. Install an arm64 Miniconda first." >&2; exit 1; }

setup_one() {
  local backend="$1"
  local mapping env py src
  mapping="$(env_for "$backend")"
  if [ -z "$mapping" ]; then
    echo "!! unknown backend '$backend' (valid: parakeet faster-whisper whisper emotion sensevoice) — skipping"
    return 1
  fi
  read -r env py src <<<"$mapping"

  echo ""
  echo "############################################################"
  echo "# $backend  ->  env '$env'  (python $py, from $src)"
  echo "############################################################"

  if conda env list | awk '{print $1}' | grep -qx "$env"; then
    echo "==> env '$env' already exists — reusing it"
  else
    echo "==> creating env '$env' (python $py)"
    conda create -y -n "$env" "python=$py"
  fi

  echo "==> installing ffmpeg into '$env'"
  conda install -y -n "$env" -c conda-forge ffmpeg

  echo "==> installing deps from $src"
  conda run --no-capture-output -n "$env" pip install -r "$src"

  conda run -n "$env" python -c "import torch; print('    MPS available:', torch.backends.mps.is_available())"
}

failed=""
for b in "${BACKENDS[@]}"; do
  # Subshell keeps `set -e` active inside setup_one (abort that env on first
  # error) while the `||` lets the remaining backends still run.
  if ! ( set -e; setup_one "$b" ); then
    failed="$failed $b"
    echo "!! backend '$b' failed — continuing with the rest"
  fi
done

echo ""
echo "============================================================"
if [ -n "$failed" ]; then
  echo " Finished WITH FAILURES:$failed"
  echo " (re-run just those: bash scripts/setup-native.sh$failed)"
else
  echo " All requested backends set up successfully."
fi
echo ""
echo " One-time manual steps:"
echo "   conda run -n fasterwhisper huggingface-cli login   # token is shared across envs"
echo "   accept terms once at:"
echo "     https://huggingface.co/pyannote/speaker-diarization-3.0"
echo "     https://huggingface.co/pyannote/segmentation-3.0"
echo ""
echo " Test each backend (first run downloads its model):"
echo "   conda activate parakeettdt   && python cli/transcribe.py <audio> --model parakeet-int8"
echo "   conda activate fasterwhisper && python cli/transcribe.py <audio> --model faster-whisper-de"
echo "   conda activate whisper-clean && python cli/transcribe.py <audio> --model stable-whisper-base"
echo "   conda activate whisper-clean && python cli/transcribe.py <audio> --model whisper-base   # same env"
echo ""
echo " Emotion layer (optional, additive — needs the 'emotion' / 'sensevoice' envs):"
echo "   bash scripts/setup-native.sh emotion sensevoice    # one-time, opt-in"
echo "   conda activate fasterwhisper && python cli/transcribe.py <audio> --model faster-whisper-de --emotion text"
echo "   conda activate fasterwhisper && python cli/transcribe.py <audio> --model faster-whisper-de --emotion audio"
echo "   conda activate sensevoice    && python cli/transcribe.py <audio> --model sensevoice-small"
echo ""
echo " If any 'MPS available' printed False, your conda is x86_64 (Rosetta) —"
echo " reinstall an arm64 (Apple Silicon) Miniconda to get the GPU speedup."
echo "============================================================"
