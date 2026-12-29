"""
Configure which Python interpreter to use for each pipeline family.

This only matters for **multi-env setups** (e.g. local development with
separate conda envs per backend, or cluster/SLURM jobs) where the running
process and the pipeline's dependencies live in different environments.

Resolution order per backend:
  1. Explicit override via env var (e.g. `PARAKEET_PYTHON_BIN=/path/to/python`)
  2. Auto-detected conda env by name (only matches if that env exists locally)
  3. Fallback to `sys.executable` — i.e. "run in the current process' env"

In the Docker images (one backend's deps per image/venv — see docker/), none
of the named conda envs exist, so every backend resolves to (3) and pipelines
run their worker subprocesses in the very venv they were installed into. No
edits needed there. Locally, if you keep using the conda envs documented
below, nothing changes either — auto-detection still finds them by name.

To point at a custom interpreter (e.g. a differently-named env, or a venv on
a cluster), set the matching `*_PYTHON_BIN` environment variable instead of
editing this file.
"""
import os
import shutil
import sys


def _conda_python(env_name: str) -> str:
    """Try to resolve a conda env's python by name, fall back to current interpreter."""
    home = os.path.expanduser("~")
    candidates = [
        f"{home}/anaconda3/envs/{env_name}/bin/python",
        f"{home}/miniconda3/envs/{env_name}/bin/python",
        f"/opt/anaconda3/envs/{env_name}/bin/python",
        f"/opt/miniconda3/envs/{env_name}/bin/python",
    ]
    for path in candidates:
        if shutil.which(path) or os.path.isfile(path):
            return path
    return sys.executable  # fallback to current env


def _resolve(env_var: str, conda_env_name: str) -> str:
    """Env var override > auto-detected conda env > current interpreter."""
    return os.environ.get(env_var) or _conda_python(conda_env_name)


# ---------------------------------------------------------------
# Backend -> interpreter. Override per-backend via env vars
# (PARAKEET_PYTHON_BIN, FASTER_WHISPER_PYTHON_BIN, WHISPER_PYTHON_BIN,
# STABLE_WHISPER_PYTHON_BIN) instead of editing the conda env names below.
# ---------------------------------------------------------------

PARAKEET_PYTHON        = _resolve("PARAKEET_PYTHON_BIN", "parakeettdt")        # env with onnx_asr, pyannote
FASTER_WHISPER_PYTHON  = _resolve("FASTER_WHISPER_PYTHON_BIN", "fasterwhisper") # env with faster-whisper, pyannote
WHISPER_PYTHON         = _resolve("WHISPER_PYTHON_BIN", "whisper-clean")        # whisper-clean serves BOTH openai-whisper (segment-level) and stable-whisper
STABLE_WHISPER_PYTHON  = _resolve("STABLE_WHISPER_PYTHON_BIN", "whisper-clean") # env with stable-whisper (word-level)

# Modular emotion-recognition layer (pipeline/emotion/) — optional, additive.
# The 'emotion' env hosts BOTH the text (XLM-RoBERTa) and audio (wav2vec2)
# workers; SenseVoice (multi-task ASR+SER) gets its own env.
EMOTION_PYTHON         = _resolve("EMOTION_PYTHON_BIN", "emotion")             # env with transformers + soundfile (approaches 2 & 3)
SENSEVOICE_PYTHON      = _resolve("SENSEVOICE_PYTHON_BIN", "sensevoice")       # env with funasr/modelscope (approach 1)
