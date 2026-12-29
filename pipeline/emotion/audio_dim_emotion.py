"""Approach 3b — dimensional audio-emotion step (arousal / dominance / valence).

Same mechanics as :mod:`pipeline.emotion.audio_emotion` (one 16 kHz clip per
transcript segment, classified in the isolated ``emotion`` env subprocess), but
the model is the audeering wav2vec2-large-robust MSP-Podcast regressor, which
predicts continuous affect dimensions instead of categorical emotions. Kept as a
*separate* backend so the categorical emo-DB ``audio`` provider stays available
side by side for comparison.

The lossless output is the {arousal, dominance, valence} dict stored in
``emotion_scores``; ``emotion``/``emotion_raw`` carry a derived coarse label
(valence/arousal quadrant) only so it lines up with the categorical providers.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from pipeline.emotion.audio_emotion import _build_clips
from pipeline.emotion.base import apply_emotion
from pipeline.emotion._util import read_json, run_worker, worker_path, write_json

DEFAULT_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
_WORKER = "emotion_audio_dim_worker.py"


def annotate(
    result: dict,
    wav_path: str,
    *,
    python_bin: Optional[str] = None,
    hf_token: str = "",
    upload_dir: str = "",
    model_id: str = DEFAULT_MODEL,
    **_,
) -> dict:
    segments = result.get("segments") or []
    if not segments or not wav_path or not os.path.exists(wav_path):
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    entries, temp_paths = _build_clips(wav_path, segments, upload_dir)
    if not entries:
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    manifest = os.path.join(upload_dir, "emo_audio_dim_manifest.json")
    out_path = os.path.join(upload_dir, "emo_audio_dim_out.json")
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
            apply_emotion(seg, res["label"], res.get("scores", {}), source="audio-dim")

    return {
        "emotion_time": elapsed,
        "model_load_time": float(payload.get("model_load_time", 0.0)),
    }
