"""Approach 2 — modular text-emotion step.

Takes the already-transcribed segment texts and classifies each one with a
German text-emotion model (default: ChrisLalk/German-Emotions, an XLM-RoBERTa
fine-tune over the 27 GoEmotions labels). Pure post-processing: it reads
``result['segments']`` and writes emotion fields back onto them.

The model runs in a subprocess (``api/emotion_text_worker.py``) so its
transformers/torch deps live in the isolated ``emotion`` env.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from pipeline.emotion.base import apply_emotion
from pipeline.emotion._util import read_json, run_worker, worker_path, write_json

DEFAULT_MODEL = "ChrisLalk/German-Emotions"
_WORKER = "emotion_text_worker.py"


def annotate(
    result: dict,
    wav_path: str,  # unused (text-only) — kept for the uniform provider signature
    *,
    python_bin: Optional[str] = None,
    hf_token: str = "",
    upload_dir: str = "",
    model_id: str = DEFAULT_MODEL,
    min_conf: float = 0.0,
    **_,
) -> dict:
    segments = result.get("segments") or []
    texts = [str(seg.get("text", "")).strip() for seg in segments]
    if not any(texts):
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    in_path = os.path.join(upload_dir, "emotion_text_in.json")
    out_path = os.path.join(upload_dir, "emotion_text_out.json")
    write_json(in_path, {"texts": texts})

    t0 = time.perf_counter()
    try:
        run_worker(python_bin, worker_path(_WORKER), [in_path, model_id, out_path], hf_token=hf_token)
        payload = read_json(out_path)
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)
    elapsed = time.perf_counter() - t0

    results = payload.get("results", [])
    for seg, res in zip(segments, results):
        # Empty-text segments get a neutral/empty result from the worker; skip those.
        if res and res.get("label"):
            apply_emotion(seg, res["label"], res.get("scores", {}), source="text", min_conf=min_conf)

    return {
        "emotion_time": elapsed,
        "model_load_time": float(payload.get("model_load_time", 0.0)),
    }
