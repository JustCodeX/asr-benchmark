"""Approach 1 as a SER-only provider.

Uses SenseVoice-Small's emotion head to annotate the segments of a transcript
produced by *any* ASR backend — the "use SenseVoice like approach 2, but acoustic"
idea. One clip is cut per segment and classified via ``api/sensevoice_worker.py``
(the same worker the full SenseVoice pipeline uses); only the emotion tag is kept.

Use ``--model sensevoice-*`` instead if you want SenseVoice to do the ASR too;
this provider is for comparing its SER against the text/audio backends on top of
a shared transcript.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

from pipeline.audio import extract_chunk
from pipeline.emotion.base import apply_emotion
from pipeline.emotion._util import read_json, run_worker, worker_path, write_json

DEFAULT_MODEL = "iic/SenseVoiceSmall"
_WORKER = "sensevoice_worker.py"
_MIN_CLIP_SECONDS = 0.15


def _build_clips(wav_path: str, segments: list, upload_dir: str) -> Tuple[List[dict], List[str]]:
    entries: List[dict] = []
    temp_paths: List[str] = []
    for idx, seg in enumerate(segments):
        start = max(0.0, float(seg.get("start", 0.0)))
        end = max(start, float(seg.get("end", 0.0)))
        if end - start < _MIN_CLIP_SECONDS:
            continue
        clip = os.path.join(upload_dir, f"emo_sv_{idx:04d}.wav")
        extract_chunk(wav_path, clip, start, end - start)
        temp_paths.append(clip)
        entries.append({"wav": clip, "index": idx, "offset": start,
                        "speaker": str(seg.get("speaker", "SPEAKER_00"))})
    return entries, temp_paths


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

    manifest = os.path.join(upload_dir, "emo_sv_manifest.json")
    out_path = os.path.join(upload_dir, "emo_sv_out.json")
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

    by_index = {r["index"]: r for r in payload.get("results", []) if r.get("index") is not None}
    for idx, seg in enumerate(segments):
        res = by_index.get(idx)
        if res and res.get("label"):
            apply_emotion(seg, res["label"], res.get("scores", {}), source="sensevoice")

    return {
        "emotion_time": elapsed,
        "model_load_time": float(payload.get("model_load_time", 0.0)),
    }
