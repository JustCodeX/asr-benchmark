"""Modular speech-emotion-recognition (SER) layer.

This package is an *optional, additive* post-processing step. The existing ASR
pipelines are never modified — a transcription result is produced as before and
then, only if an emotion backend is requested, its segments are annotated with
emotion fields here.

Three interchangeable providers share one output schema (see ``base.py``) so the
three research approaches can be compared directly:

    "text"       — German text-emotion classifier on the segment transcripts
                   (ChrisLalk/German-Emotions, XLM-RoBERTa)             [approach 2]
    "audio"      — wav2vec2 audio-emotion classifier on per-segment clips
                   (padmalcom/wav2vec2-large-emotion-detection-german)  [approach 3]
    "sensevoice" — SenseVoice-Small used in SER-only mode over clips    [approach 1, SER]

Approach 1 as a *full ASR pipeline* (ASR + emotion in one) lives separately in
``api/pipelines/sensevoice_pipeline.py`` and emits the same emotion schema
directly, so it needs no post-step.

The single entry point ``annotate_emotions`` dispatches to a provider and
**swallows every exception**: if the emotion step fails, the transcript is
returned unchanged and the rest of the run is unaffected.
"""
from __future__ import annotations

import sys
import time
from typing import Optional

VALID_BACKENDS = ("none", "text", "audio", "audio-dim", "fusion", "sensevoice")


def annotate_emotions(
    result: dict,
    wav_path: str,
    backend: Optional[str],
    *,
    python_bin: Optional[str] = None,
    hf_token: str = "",
    upload_dir: str = "",
    **opts,
) -> dict:
    """Annotate ``result['segments']`` in place with emotion fields.

    Never raises: on any error (missing env, model download failure, worker
    crash, ...) it logs a warning and returns ``result`` untouched. Returns the
    same ``result`` object for convenience.
    """
    if backend in (None, "", "none"):
        return result

    t0 = time.perf_counter()
    try:
        if backend == "text":
            from pipeline.emotion.text_emotion import annotate
        elif backend == "audio":
            from pipeline.emotion.audio_emotion import annotate
        elif backend == "audio-dim":
            from pipeline.emotion.audio_dim_emotion import annotate
        elif backend == "fusion":
            from pipeline.emotion.fusion import annotate
        elif backend == "sensevoice":
            from pipeline.emotion.sensevoice import annotate
        else:
            raise ValueError(f"unknown emotion backend {backend!r} (valid: {VALID_BACKENDS})")

        info = annotate(
            result,
            wav_path,
            python_bin=python_bin,
            hf_token=hf_token,
            upload_dir=upload_dir,
            **opts,
        ) or {}

        result["emotion_backend"] = backend
        result["emotion_time"] = float(info.get("emotion_time", time.perf_counter() - t0))
        result["emotion_model_load_time"] = float(info.get("model_load_time", 0.0))
    except Exception as exc:  # noqa: BLE001 — deliberately broad: never break the run
        print(
            f"[emotion] backend {backend!r} failed — leaving transcript unannotated: {exc}",
            file=sys.stderr,
        )
    return result
