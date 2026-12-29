"""Central device detection for the transcription pipeline.

Call detect_device() once at startup. The result is a plain string:
  "cuda"  — NVIDIA GPU available
  "mps"   — Apple Silicon GPU available
  "cpu"   — CPU only

Workers read TRANSCRIBE_DEVICE from the environment so they don't re-detect.
"""
import os


def detect_device() -> str:
    """Return the best available compute device."""
    override = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if override in ("cuda", "mps", "cpu"):
        return override

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def supports_vram(device: str) -> bool:
    return device in ("cuda", "mps")
