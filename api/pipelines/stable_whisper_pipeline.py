"""Stable-Whisper pipeline (tiny → medium) + pyannote diarization.

When diarization is enabled (default): ASR-first on full audio, then pyannote
and post-hoc speaker assignment via word-level majority vote — preserves
continuous ASR context for best WER.

When `diarize_first` is enabled: run pyannote first, then transcribe one clip
per merged speaker turn via the worker manifest path.

When diarization is disabled: single-pass ASR as before.
"""
import sys
import os
import gc
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pipelines.diarize_first_utils import build_turn_manifest, cleanup_paths
from pipeline.speaker import _merge_turns, assign_speakers_from_turns, find_overlap_regions, group_into_segments, tag_overlapping
from pipeline.speaker import _segment_from_words, nudge_bridge_words

_WHISPER_WORKER  = Path(__file__).resolve().parent.parent / "openai_whisper_worker.py"
_PYANNOTE_WORKER = Path(__file__).resolve().parent.parent / "pyannote_worker.py"

MIN_TURN_DURATION = 1.0


def _format_speaker(raw: str) -> str:
    m = re.search(r"(\d+)$", str(raw))
    return f"SPEAKER_{int(m.group(1)):02d}" if m else str(raw)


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
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    if hf_token:
        env["HF_TOKEN"] = hf_token

    # ------------------------------------------------------------------ #
    # Diarize-first path                                                  #
    # ------------------------------------------------------------------ #
    run_diarize_first = diarize_first and use_diarization and bool(hf_token)
    if run_diarize_first:
        diar_output = os.path.join(upload_dir, "sw_diar.json")
        print("Diarizing...")
        t = time.perf_counter()
        subprocess.run(
            [python, str(_PYANNOTE_WORKER),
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

        manifest_path, temp_paths = build_turn_manifest(wav_path, merged_turns, upload_dir, "sw")
        asr_output = os.path.join(upload_dir, "sw_asr.json")
        try:
            print(f"Transcribing with stable-whisper {model_id}...")
            subprocess.run(
                [python, str(_WHISPER_WORKER), manifest_path, model_id, language, asr_output],
                check=True, env=env,
            )
            with open(asr_output) as f:
                asr_payload = json.load(f)
        finally:
            cleanup_paths(temp_paths + [asr_output])

        words              = asr_payload.get("words", [])
        model_load_time    = asr_payload.get("model_load_time", 0.0)
        transcription_time = asr_payload.get("transcription_time", 0.0)

        if progress_cb:
            progress_cb(1, 1)

        t = time.perf_counter()
        if segment_from_turns and merged_turns:
            segments = []
            used_word_idxs: set[int] = set()
            for i, turn in enumerate(merged_turns):
                ts = float(turn.get('start', 0.0))
                te = float(turn.get('end', 0.0))
                spk = turn.get('speaker')
                part_words = []
                for idx, w in enumerate(words):
                    if idx in used_word_idxs:
                        continue
                    if float(w.get('start', 0.0)) < te and float(w.get('end', 0.0)) > ts:
                        part_words.append(w)
                        used_word_idxs.add(idx)
                if not part_words:
                    continue
                seg = _segment_from_words(len(segments), part_words, spk)
                seg['start'] = ts
                seg['end'] = te
                segments.append(seg)
        else:
            segments = [dict(s) for s in group_into_segments(words)]
        handoff_time = time.perf_counter() - t

        if overlap_regions:
            tag_overlapping(words, overlap_regions)
            tag_overlapping(segments, overlap_regions)

        if not segments:
            full_text = " ".join(w.get("word", "") for w in words).strip()
            segments = [{
                "id": 0,
                "start":   words[0]["start"] if words else 0.0,
                "end":     words[-1]["end"]   if words else 0.0,
                "text":    full_text,
                "speaker": "SPEAKER_00",
            }]

        gc.collect()

        return {
            "segments":              segments,
            "text":                  " ".join(s["text"] for s in segments),
            "words":                 words,
            "raw_turns":             raw_turns,
            "merged_turns":          merged_turns,
            "transcription_time":    transcription_time,
            "diarization_time":      diarization_time,
            "handoff_time":          handoff_time,
            "model_load_time":       model_load_time,
            "chunk_extraction_time": 0.0,
            "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": run_diarize_first},
        }

    # ------------------------------------------------------------------ #
    # ASR-first path (default when diarizing): single full-audio pass,    #
    # then pyannote, then post-hoc speaker assignment via word-level      #
    # majority vote — preserves continuous ASR context for best WER.      #
    # ------------------------------------------------------------------ #
    if use_diarization and hf_token:
        diar_output = os.path.join(upload_dir, "sw_diar.json")
        t = time.perf_counter()
        subprocess.run(
            [python, str(_PYANNOTE_WORKER),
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

        asr_output = os.path.join(upload_dir, "sw_asr.json")
        print(f"Transcribing with stable-whisper {model_id}...")
        subprocess.run(
            [python, str(_WHISPER_WORKER), wav_path, model_id, language, asr_output],
            check=True, env=env,
        )
        with open(asr_output) as f:
            asr_payload = json.load(f)
        os.remove(asr_output)

        words              = asr_payload.get("words", [])
        model_load_time    = asr_payload.get("model_load_time", 0.0)
        transcription_time = asr_payload.get("transcription_time", 0.0)

        assign_speakers_from_turns(words, merged_turns, onset_bias=onset_bias, smoothing=smoothing)
        nudge_bridge_words(words, max_word_duration=0.45)

        if progress_cb:
            progress_cb(1, 1)

        t = time.perf_counter()
        if segment_from_turns and merged_turns:
            segments = []
            used_word_idxs: set[int] = set()
            for turn in merged_turns:
                ts = float(turn.get('start', 0.0))
                te = float(turn.get('end', 0.0))
                spk = turn.get('speaker')
                part_words = []
                for idx, w in enumerate(words):
                    if idx in used_word_idxs:
                        continue
                    if float(w.get('start', 0.0)) < te and float(w.get('end', 0.0)) > ts:
                        part_words.append(w)
                        used_word_idxs.add(idx)
                if not part_words:
                    continue
                seg = _segment_from_words(len(segments), part_words, spk)
                seg['start'] = ts
                seg['end'] = te
                segments.append(seg)
        else:
            segments = [dict(s) for s in group_into_segments(words)]
        handoff_time = time.perf_counter() - t

        if overlap_regions:
            tag_overlapping(words, overlap_regions)
            tag_overlapping(segments, overlap_regions)

        if not segments:
            full_text = " ".join(w.get("word", "") for w in words).strip()
            segments = [{
                "id": 0,
                "start":   words[0]["start"] if words else 0.0,
                "end":     words[-1]["end"]   if words else 0.0,
                "text":    full_text,
                "speaker": "SPEAKER_00",
            }]

        gc.collect()

        return {
            "segments":              segments,
            "text":                  " ".join(s["text"] for s in segments),
            "words":                 words,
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

    asr_output = os.path.join(upload_dir, "sw_asr.json")
    print(f"Transcribing with stable-whisper {model_id}...")
    subprocess.run(
        [python, str(_WHISPER_WORKER), wav_path, model_id, language, asr_output],
        check=True, env=env,
    )

    with open(asr_output) as f:
        asr_payload = json.load(f)
    os.remove(asr_output)

    words              = asr_payload.get("words", [])
    full_text          = asr_payload.get("text", "")
    model_load_time    = asr_payload.get("model_load_time", 0.0)
    transcription_time = asr_payload.get("transcription_time", 0.0)

    if progress_cb:
        progress_cb(1, 1)

    segments = [{
        "id": 0,
        "start":   words[0]["start"] if words else 0.0,
        "end":     words[-1]["end"]   if words else 0.0,
        "text":    full_text,
        "speaker": "SPEAKER_00",
    }]

    gc.collect()

    return {
        "segments":              segments,
        "text":                  full_text,
        "words":                 words,
        "raw_turns":             [],
        "merged_turns":          [],
        "transcription_time":    transcription_time,
        "diarization_time":      0.0,
        "handoff_time":          0.0,
        "model_load_time":       model_load_time,
        "chunk_extraction_time": 0.0,
    }
