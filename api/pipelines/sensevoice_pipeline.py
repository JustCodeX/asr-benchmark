"""SenseVoice + pyannote pipeline (approach 1 — multi-task ASR + SER).

SenseVoice produces transcript *and* a speech-emotion tag per utterance, but is
utterance-level (no word timestamps). So this pipeline is diarize-first: run
pyannote, transcribe one clip per merged speaker turn, and build one segment per
turn carrying both the text and the emotion. Word-level timestamps are
synthesised by spreading the turn's tokens evenly across the turn (gives WDER a
usable approximation; segments remain authoritative).

Mirrors the diarize-first branch of ``faster_whisper_pipeline.transcribe`` and
returns the same dict contract — plus an ``emotion`` field per segment (schema
from ``pipeline.emotion.base``), so report/protocol render it like any other
emotion backend. Runs in the isolated ``sensevoice`` env (funasr + pyannote).
"""
import sys
import os
import json
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pipeline.audio import extract_chunk, get_duration
from pipeline.emotion.base import apply_emotion
from pipeline.speaker import _merge_turns, find_overlap_regions, tag_overlapping
from pipeline.text import clean_text

_PYANNOTE_WORKER = Path(__file__).resolve().parent.parent / "pyannote_worker.py"
_SENSEVOICE_WORKER = Path(__file__).resolve().parent.parent / "sensevoice_worker.py"


def _cleanup(paths) -> None:
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


def _synth_words(text: str, start: float, end: float, speaker: str) -> list:
    """Spread a turn's tokens evenly across [start, end] as pseudo word timings."""
    tokens = [t for t in clean_text(text).split() if t]
    if not tokens:
        return []
    step = max(0.0, end - start) / len(tokens)
    words = []
    for i, tok in enumerate(tokens):
        ws = start + i * step
        we = end if i == len(tokens) - 1 else start + (i + 1) * step
        words.append({
            "start": round(ws, 3), "end": round(we, 3),
            "word": tok, "raw_token": tok, "speaker": speaker,
        })
    return words


def transcribe(
    wav_path: str,
    model_id: str,
    language: str = "de",
    num_speakers: Optional[int] = None,
    use_diarization: bool = True,
    hf_token: str = "",
    upload_dir: str = "",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    python_bin: Optional[str] = None,
    onset_bias: Optional[float] = None,
    smoothing: bool = False,
    segment_from_turns: bool = False,
    diarize_first: bool = False,
) -> dict:
    python = python_bin or sys.executable
    audio_duration = get_duration(wav_path)
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    if hf_token:
        env["HF_TOKEN"] = hf_token

    diarization_time = 0.0
    raw_turns: list = []
    merged_turns: list = []
    overlap_regions: list = []

    if use_diarization and hf_token:
        diar_output = os.path.join(upload_dir, "sv_diar.json")
        t = time.perf_counter()
        subprocess.run([
            python, str(_PYANNOTE_WORKER),
            wav_path, str(num_speakers) if num_speakers else "None", diar_output, hf_token,
        ], check=True, env=env)
        diarization_time = time.perf_counter() - t
        with open(diar_output) as f:
            diar_data = json.load(f)
        os.remove(diar_output)
        raw_turns = [dict(turn) for turn in diar_data.get("raw_turns", diar_data["turns"])]
        merged_turns = _merge_turns(raw_turns)
        overlap_regions = diar_data.get("overlaps", find_overlap_regions(raw_turns))

    # diarize-first: one clip per speaker turn — good per-speaker attribution and
    # a distinct emotion per turn (the recommended mode).
    # asr-first: one whole-audio pass. SenseVoice has no word timestamps, so the
    # transcript can't be split across speakers — a single segment with the
    # whole-audio text and one global emotion (raw pyannote turns are still kept
    # for DER(raw)). Mirrors the asr-first/diarize-first switch of the other
    # pipelines so the two orders are comparable.
    if diarize_first and merged_turns:
        clip_units = merged_turns
        mode_diarize_first = True
    else:
        clip_units = [{"start": 0.0, "end": audio_duration, "speaker": "SPEAKER_00"}]
        mode_diarize_first = False

    # One clip per unit; manifest carries the unit index for robust alignment.
    entries: list = []
    temp_paths: list = []
    for idx, turn in enumerate(clip_units):
        start = max(0.0, float(turn.get("start", 0.0)))
        end = max(start, float(turn.get("end", 0.0)))
        if end - start <= 0.0:
            continue
        clip = os.path.join(upload_dir, f"sv_turn_{idx:03d}.wav")
        extract_chunk(wav_path, clip, start, end - start)
        temp_paths.append(clip)
        entries.append({"wav": clip, "index": idx, "offset": start,
                        "speaker": str(turn.get("speaker", "SPEAKER_00"))})

    manifest = os.path.join(upload_dir, "sv_manifest.json")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)
    temp_paths.append(manifest)

    asr_output = os.path.join(upload_dir, "sv_asr.json")
    try:
        subprocess.run([python, str(_SENSEVOICE_WORKER), manifest, model_id, asr_output],
                       check=True, env=env)
        with open(asr_output) as f:
            payload = json.load(f)
    finally:
        _cleanup(temp_paths + [asr_output])

    res_by_index = {r["index"]: r for r in payload.get("results", []) if r.get("index") is not None}
    model_load_time = float(payload.get("model_load_time", 0.0))
    transcription_time = float(payload.get("transcription_time", 0.0))

    segments: list = []
    words: list = []
    for idx, turn in enumerate(clip_units):
        res = res_by_index.get(idx)
        if not res:
            continue
        text = clean_text(res.get("text", ""))
        if not text:
            continue
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", 0.0))
        speaker = str(turn.get("speaker", "SPEAKER_00"))
        seg = {"id": len(segments), "start": start, "end": end, "text": text, "speaker": speaker}
        if res.get("label"):
            apply_emotion(seg, res["label"], res.get("scores", {}), source="sensevoice")
        segments.append(seg)
        words.extend(_synth_words(text, start, end, speaker))

    if overlap_regions:
        tag_overlapping(words, overlap_regions)
        tag_overlapping(segments, overlap_regions)

    if not segments:
        segments = [{"id": 0, "start": 0.0, "end": audio_duration, "text": "", "speaker": "SPEAKER_00"}]

    if progress_cb:
        progress_cb(1, 1)

    return {
        "segments":              segments,
        "text":                  " ".join(s["text"] for s in segments),
        "words":                 words,
        "raw_turns":             raw_turns,
        "merged_turns":          merged_turns,
        # segment_from_turns=True so the frontends keep SenseVoice's segments as-is
        # (it has no real word timestamps to re-nudge/re-group from). diarize_first
        # reflects the actual order for the output filename + report.
        "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing,
                                  "segment_from_turns": True, "diarize_first": mode_diarize_first},
        "transcription_time":    transcription_time,
        "model_load_time":       model_load_time,
        "diarization_time":      diarization_time,
        "handoff_time":          0.0,
        "chunk_extraction_time": 0.0,
    }
