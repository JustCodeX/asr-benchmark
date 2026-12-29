"""Approach 3 — all-in-one audio-emotion step.

Classifies emotion directly from audio (no text) with a wav2vec2 audio
classifier (default: padmalcom/wav2vec2-large-emotion-detection-german). One
clip is cut per transcript segment, each clip is classified, and the emotion is
written back onto the corresponding segment.

The model runs in a subprocess (``api/emotion_audio_worker.py``) in the isolated
``emotion`` env. Clip↔segment alignment is by explicit index (segments that are
too short to classify are simply left unannotated), so a dropped clip never
shifts the rest.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

from pipeline.audio import extract_chunk
from pipeline.emotion.base import apply_emotion
from pipeline.emotion._util import read_json, run_worker, worker_path, write_json

DEFAULT_MODEL = "padmalcom/wav2vec2-large-emotion-detection-german"
_WORKER = "emotion_audio_worker.py"
_MIN_CLIP_SECONDS = 0.15  # shorter than this isn't worth classifying


def _build_clips(wav_path: str, segments: list, upload_dir: str) -> Tuple[List[dict], List[str]]:
    """One 16 kHz clip per segment; manifest entries carry the segment index."""
    entries: List[dict] = []
    temp_paths: List[str] = []
    for idx, seg in enumerate(segments):
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start, float(seg.get("end", 0.0)))
        if end - start < _MIN_CLIP_SECONDS:
            continue
        clip = os.path.join(upload_dir, f"emo_audio_{idx:04d}.wav")
        extract_chunk(wav_path, clip, start, end - start)
        temp_paths.append(clip)
        entries.append({"wav": clip, "index": idx})
    return entries, temp_paths


def annotate(
    result: dict,
    wav_path: str,
    *,
    python_bin: Optional[str] = None,
    hf_token: str = "",
    upload_dir: str = "",
    model_id: str = DEFAULT_MODEL,
    min_conf: float = 0.0,
    **_,
) -> dict:
    segments = result.get("segments") or []
    if not segments or not wav_path or not os.path.exists(wav_path):
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    entries, temp_paths = _build_clips(wav_path, segments, upload_dir)
    if not entries:
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    manifest = os.path.join(upload_dir, "emo_audio_manifest.json")
    out_path = os.path.join(upload_dir, "emo_audio_out.json")
    write_json(manifest, entries)

    t0 = time.perf_counter()
    try:
        run_worker(python_bin, worker_path(_WORKER), [manifest, model_id, out_path], hf_token=hf_token)
        payload = read_json(out_path)
    finally:
        for p in (*temp_paths, manifest, out_path):
            if os.path.exists(p):
                os.remove(p)
    elapsed = time.perf_counter() - t0

    by_index = {r["index"]: r for r in payload.get("results", []) if "index" in r}
    for idx, seg in enumerate(segments):
        res = by_index.get(idx)
        if res and res.get("label"):
            apply_emotion(seg, res["label"], res.get("scores", {}), source="audio", min_conf=min_conf)

    return {
        "emotion_time": elapsed,
        "model_load_time": float(payload.get("model_load_time", 0.0)),
    }
