"""Approach 4 — late fusion of text (valence) and audio-dim (arousal).

Standard SER finding: the *semantic* channel (text) carries **valence** (is the
content positive or negative), while the *prosodic* channel (audio) carries
**arousal** (how activated the voice is). This backend runs both — the German
text-emotion model and the audeering dimensional audio model — on the same
segments and fuses them:

    valence sign  ← text coarse label   (joy → +, anger/sadness/fear/disgust → −)
    arousal       ← audio-dim regression

    +valence              → joy
    −valence, high arousal → anger   (activated negative: anger/fear/frustration)
    −valence, low arousal  → sadness (deactivated negative)
    neutral valence        → neutral

This splits the negative quadrant (which neither channel does well alone: text
can't tell anger from sadness, audio-dim can't sign the valence) and avoids the
emo-DB anger/fear bias entirely. The raw inputs (text label, arousal, valence
sign) are kept in ``emotion_scores``.

Runs both workers in the isolated ``emotion`` env. Additive & fail-soft like the
other providers.
"""
from __future__ import annotations

import os
import time
from typing import Optional

from pipeline.emotion.audio_emotion import _build_clips
from pipeline.emotion.base import apply_emotion, normalize_label
from pipeline.emotion._util import read_json, run_worker, worker_path, write_json

TEXT_MODEL = "ChrisLalk/German-Emotions"
DIM_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
_TEXT_WORKER = "emotion_text_worker.py"
_DIM_WORKER = "emotion_audio_dim_worker.py"

_POSITIVE = {"joy"}
_NEGATIVE = {"anger", "sadness", "fear", "disgust"}
_AROUSAL_HIGH = 0.55   # audeering arousal above this counts as activated


def _valence_sign(text_coarse: str) -> int:
    if text_coarse in _POSITIVE:
        return 1
    if text_coarse in _NEGATIVE:
        return -1
    return 0


def _fuse(v_sign: int, arousal: Optional[float]) -> str:
    if v_sign > 0:
        return "joy"
    if v_sign < 0:
        if arousal is not None and arousal >= _AROUSAL_HIGH:
            return "anger"      # activated negative
        return "sadness"        # deactivated negative
    return "neutral"


def annotate(
    result: dict,
    wav_path: str,
    *,
    python_bin: Optional[str] = None,
    hf_token: str = "",
    upload_dir: str = "",
    **_,
) -> dict:
    segments = result.get("segments") or []
    if not segments:
        return {"emotion_time": 0.0, "model_load_time": 0.0}

    t0 = time.perf_counter()
    load_time = 0.0

    # --- text channel (valence) ---
    text_results = []
    texts = [str(seg.get("text", "")).strip() for seg in segments]
    if any(texts):
        tin = os.path.join(upload_dir, "fusion_text_in.json")
        tout = os.path.join(upload_dir, "fusion_text_out.json")
        write_json(tin, {"texts": texts})
        try:
            run_worker(python_bin, worker_path(_TEXT_WORKER), [tin, TEXT_MODEL, tout], hf_token=hf_token)
            tpayload = read_json(tout)
            text_results = tpayload.get("results", [])
            load_time += float(tpayload.get("model_load_time", 0.0))
        finally:
            for p in (tin, tout):
                if os.path.exists(p):
                    os.remove(p)

    # --- audio channel (arousal) ---
    dim_by_idx = {}
    if wav_path and os.path.exists(wav_path):
        entries, temp_paths = _build_clips(wav_path, segments, upload_dir)
        if entries:
            man = os.path.join(upload_dir, "fusion_dim_manifest.json")
            aout = os.path.join(upload_dir, "fusion_dim_out.json")
            write_json(man, entries)
            try:
                run_worker(python_bin, worker_path(_DIM_WORKER), [man, DIM_MODEL, aout], hf_token=hf_token)
                apayload = read_json(aout)
                dim_by_idx = {r["index"]: r for r in apayload.get("results", []) if "index" in r}
                load_time += float(apayload.get("model_load_time", 0.0))
            finally:
                for p in (*temp_paths, man, aout):
                    if os.path.exists(p):
                        os.remove(p)

    # --- fuse per segment ---
    for idx, seg in enumerate(segments):
        tr = text_results[idx] if idx < len(text_results) else None
        text_coarse = normalize_label(tr.get("label", ""), "text") if tr else "neutral"
        v_sign = _valence_sign(text_coarse)
        arousal = (dim_by_idx.get(idx) or {}).get("scores", {}).get("arousal")
        if arousal is None and not tr:
            continue
        label = _fuse(v_sign, arousal)
        # emotion_scores holds floats only (apply_emotion coerces); the text
        # valence is carried as a signed number, the text label by V's sign.
        scores = {
            "valence_sign": float(v_sign),
            "arousal": float(arousal) if arousal is not None else 0.5,
        }
        apply_emotion(seg, label, scores, source="fusion")

    return {
        "emotion_time": time.perf_counter() - t0,
        "model_load_time": load_time,
    }
