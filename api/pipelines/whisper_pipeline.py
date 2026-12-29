"""OpenAI Whisper pipeline (tiny → medium) + pyannote diarization.

When diarization is enabled (default): ASR-first on full audio, then pyannote
and post-hoc speaker assignment via segment overlap — preserves continuous
ASR context for best WER.

When `diarize_first` is enabled: run pyannote first, then transcribe one clip
per merged speaker turn via the worker manifest path.

When diarization is disabled: single-pass ASR as before.

ASR subprocess runs in the whisper-clean env; pyannote subprocess runs in the
fasterwhisper env (which has pyannote installed).
"""
import sys
import os
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pipelines.diarize_first_utils import build_turn_manifest, cleanup_paths
from pipeline.speaker import _merge_turns, choose_speaker_for_interval, find_overlap_regions, tag_overlapping

_WHISPER_SEG_WORKER = Path(__file__).resolve().parent.parent / "whisper_seg_worker.py"
_PYANNOTE_WORKER    = Path(__file__).resolve().parent.parent / "pyannote_worker.py"

MIN_TURN_DURATION = 1.0


def _format_speaker(raw: str) -> str:
    m = re.search(r"(\d+)$", str(raw))
    return f"SPEAKER_{int(m.group(1)):02d}" if m else str(raw)


def _assign_speakers_to_segments(
    segments: list,
    turns: list,
    onset_bias: Optional[float] = None,
) -> None:
    """Assign speaker to each segment using overlap plus a handoff-zone bonus."""
    for seg in segments:
        seg_s = float(seg["start"])
        seg_e = float(seg["end"])
        best_speaker, boundary_confidence = choose_speaker_for_interval(
            seg_s,
            seg_e,
            turns,
            onset_bias=onset_bias,
            frontier_window=0.20,
            frontier_weight=0.75,
        )
        seg["speaker"] = best_speaker or "SPEAKER_00"
        seg["boundary_confidence"] = boundary_confidence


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
    from env_config import WHISPER_PYTHON, FASTER_WHISPER_PYTHON

    asr_python  = python_bin or WHISPER_PYTHON
    diar_python = FASTER_WHISPER_PYTHON  # fasterwhisper env has pyannote

    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    if hf_token:
        env["HF_TOKEN"] = hf_token

    # ------------------------------------------------------------------ #
    # Diarize-first path                                                  #
    # ------------------------------------------------------------------ #
    run_diarize_first = diarize_first and use_diarization and bool(hf_token)
    if run_diarize_first:
        diar_output = os.path.join(upload_dir, "ws_diar.json")
        print("Diarizing...")
        t = time.perf_counter()
        subprocess.run(
            [diar_python, str(_PYANNOTE_WORKER),
             wav_path, str(num_speakers) if num_speakers else "None", diar_output, hf_token],
            check=True, env=env,
        )
        diarization_time = time.perf_counter() - t

        with open(diar_output) as f:
            diar_data = json.load(f)
        os.remove(diar_output)

        raw_turns = [dict(turn) for turn in diar_data.get("raw_turns", diar_data["turns"])]
        for turn in raw_turns:
            turn["speaker"] = _format_speaker(turn["speaker"])
        merged_turns = _merge_turns([dict(tr) for tr in raw_turns])
        overlap_regions = diar_data.get("overlaps", find_overlap_regions(raw_turns))

        manifest_path, temp_paths = build_turn_manifest(wav_path, merged_turns, upload_dir, "ws")
        asr_output = os.path.join(upload_dir, "ws_asr.json")
        try:
            print(f"Transcribing with Whisper {model_id}...")
            subprocess.run(
                [asr_python, str(_WHISPER_SEG_WORKER), manifest_path, model_id, language, asr_output],
                check=True, env=env,
            )
            with open(asr_output) as f:
                asr_payload = json.load(f)
        finally:
            cleanup_paths(temp_paths + [asr_output])

        segments           = asr_payload.get("segments", [])
        model_load_time    = asr_payload.get("model_load_time", 0.0)
        transcription_time = asr_payload.get("transcription_time", 0.0)

        if progress_cb:
            progress_cb(1, 1)

        if overlap_regions:
            tag_overlapping(segments, overlap_regions)

        if not segments:
            segments = [{
                "id": 0, "start": 0.0, "end": 0.0, "text": "", "speaker": "SPEAKER_00",
            }]

        full_text = " ".join(s.get("text", "") for s in segments).strip()

        return {
            "segments":              segments,
            "text":                  full_text,
            "words":                 [],
            "raw_turns":             raw_turns,
            "merged_turns":          merged_turns,
            "transcription_time":    transcription_time,
            "diarization_time":      diarization_time,
            "handoff_time":          0.0,
            "model_load_time":       model_load_time,
            "chunk_extraction_time": 0.0,
            "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": run_diarize_first},
        }

    # ------------------------------------------------------------------ #
    # ASR-first path (default when diarizing): single full-audio pass,    #
    # then pyannote, then post-hoc speaker assignment via segment-level   #
    # overlap — preserves continuous ASR context for best WER.            #
    # ------------------------------------------------------------------ #
    if use_diarization and hf_token:
        diar_output = os.path.join(upload_dir, "ws_diar.json")
        t = time.perf_counter()
        subprocess.run(
            [diar_python, str(_PYANNOTE_WORKER),
             wav_path, str(num_speakers) if num_speakers else "None", diar_output, hf_token],
            check=True, env=env,
        )
        diarization_time = time.perf_counter() - t

        with open(diar_output) as f:
            diar_data = json.load(f)
        os.remove(diar_output)

        raw_turns = [dict(turn) for turn in diar_data.get("raw_turns", diar_data["turns"])]
        for turn in raw_turns:
            turn["speaker"] = _format_speaker(turn["speaker"])
        merged_turns = _merge_turns([dict(tr) for tr in raw_turns])
        overlap_regions = diar_data.get("overlaps", find_overlap_regions(raw_turns))

        asr_output = os.path.join(upload_dir, "ws_asr.json")
        print(f"Transcribing with Whisper {model_id}...")
        subprocess.run(
            [asr_python, str(_WHISPER_SEG_WORKER), wav_path, model_id, language, asr_output],
            check=True, env=env,
        )
        with open(asr_output) as f:
            asr_payload = json.load(f)
        os.remove(asr_output)

        segments           = asr_payload.get("segments", [])
        model_load_time    = asr_payload.get("model_load_time", 0.0)
        transcription_time = asr_payload.get("transcription_time", 0.0)

        t = time.perf_counter()
        _assign_speakers_to_segments(segments, merged_turns, onset_bias=onset_bias)
        handoff_time = time.perf_counter() - t

        if progress_cb:
            progress_cb(1, 1)

        if overlap_regions:
            tag_overlapping(segments, overlap_regions)

        if not segments:
            segments = [{
                "id": 0, "start": 0.0, "end": 0.0, "text": "", "speaker": "SPEAKER_00",
            }]

        full_text = " ".join(s.get("text", "") for s in segments).strip()

        return {
            "segments":              segments,
            "text":                  full_text,
            "words":                 [],
            "raw_turns":             raw_turns,
            "merged_turns":          merged_turns,
            "transcription_time":    transcription_time,
            "diarization_time":      diarization_time,
            "handoff_time":          handoff_time,
            "model_load_time":       model_load_time,
            "chunk_extraction_time": 0.0,
            "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": False},
        }

    # ------------------------------------------------------------------ #
    # No-diarization: single-pass ASR                                      #
    # ------------------------------------------------------------------ #
    if progress_cb:
        progress_cb(0, 1)

    asr_output = os.path.join(upload_dir, "ws_asr.json")
    print(f"Transcribing with Whisper {model_id}...")
    subprocess.run(
        [asr_python, str(_WHISPER_SEG_WORKER), wav_path, model_id, language, asr_output],
        check=True, env=env,
    )

    with open(asr_output) as f:
        asr_payload = json.load(f)
    os.remove(asr_output)

    segments           = asr_payload.get("segments", [])
    full_text          = asr_payload.get("text", "")
    model_load_time    = asr_payload.get("model_load_time", 0.0)
    transcription_time = asr_payload.get("transcription_time", 0.0)

    for seg in segments:
        seg["speaker"] = "SPEAKER_00"

    if progress_cb:
        progress_cb(1, 1)

    return {
        "segments":              segments,
        "text":                  full_text,
        "words":                 [],
        "raw_turns":             [],
        "merged_turns":          [],
        "transcription_time":    transcription_time,
        "diarization_time":      0.0,
        "handoff_time":          0.0,
        "model_load_time":       model_load_time,
        "chunk_extraction_time": 0.0,
    }
