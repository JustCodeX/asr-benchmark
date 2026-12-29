import gc
import os
from typing import Any, Optional

import torch
from huggingface_hub import get_token
from pyannote.audio import Pipeline

_PIPELINE_CACHE: dict[str, Any] = {}


def _get_hf_token() -> Optional[str]:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        token = get_token()
    return token


def _default_device() -> str:
    # Honour central device detection set by transcribe.py at startup
    env = os.getenv("TRANSCRIBE_DEVICE", "").strip().lower()
    if env in ("cuda", "mps", "cpu"):
        return env
    # Fallback: detect locally (cuda → mps → cpu)
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pipeline(device: Optional[str] = None) -> Any:
    cache_key = device or _default_device()
    if cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]

    hf_token = _get_hf_token()
    target_device = torch.device(cache_key)
    load_error: Optional[Exception] = None

    for model_id in ["pyannote/speaker-diarization-3.0"]:
        try:
            print(f"Loading diarization model: {model_id}...")
            pipeline = Pipeline.from_pretrained(model_id, use_auth_token=hf_token)
            pipeline.to(target_device)
            _PIPELINE_CACHE[cache_key] = pipeline
            break
        except Exception as exc:
            print(f"  {model_id} failed: {exc}")
            load_error = exc

    if cache_key not in _PIPELINE_CACHE:
        raise RuntimeError(
            "Could not load any pyannote diarization model. "
            "Set HF_TOKEN env var and accept model terms on huggingface.co."
        ) from load_error

    return _PIPELINE_CACHE[cache_key]


def get_cached_pipeline(device: Optional[str] = None) -> Any:
    cache_key = device or _default_device()
    pipeline = _PIPELINE_CACHE.get(cache_key)
    if pipeline is None:
        raise RuntimeError(
            "Diarization pipeline not loaded. Call load_pipeline() or preload_models() first."
        )
    return pipeline


def release_pipeline(pipeline: Any) -> None:
    """Remove a pipeline from cache and free its GPU/CPU memory."""
    for key, cached in list(_PIPELINE_CACHE.items()):
        if cached is pipeline:
            del _PIPELINE_CACHE[key]
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
