"""Shared helpers for the emotion providers.

Providers drive a heavy model that lives in a *separate* environment (the
``emotion`` / ``sensevoice`` conda env). Following the project's established
worker pattern (see ``api/whisper_worker.py``), each provider runs its model in
a subprocess that reads/writes JSON, so the model's dependencies never need to
coexist with the ASR backend's.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

# pipeline/emotion/_util.py -> parents[2] == project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKER_DIR = PROJECT_ROOT / "api"


def worker_path(filename: str) -> str:
    """Absolute path to a worker script under api/."""
    return str(_WORKER_DIR / filename)


def run_worker(
    python_bin: Optional[str],
    worker: str,
    args: List[str],
    *,
    hf_token: str = "",
) -> None:
    """Run an emotion worker subprocess. Raises CalledProcessError on failure.

    Inherits the parent environment (so TRANSCRIBE_DEVICE / HF cache propagate),
    plus HF_TOKEN when provided. Mirrors how api/whisper_worker.py is invoked.
    """
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    if hf_token:
        env["HF_TOKEN"] = hf_token
    python = python_bin or sys.executable
    subprocess.run([python, worker, *args], check=True, env=env)


def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
