"""FasterWhisper + pyannote pipeline.

When diarization is enabled (default): ASR-first on full audio, then pyannote
and post-hoc speaker assignment via word-level majority vote — preserves
continuous ASR context for best WER.

When `diarize_first` is enabled: run pyannote first, then transcribe one clip
per merged speaker turn via the worker manifest path.

When diarization is disabled: chunked ASR with rolling cross-chunk context
via initial_prompt (last 50 words of previous chunk).
"""
import sys
import os
import gc
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from pipeline.audio import get_duration
from pipelines.diarize_first_utils import build_turn_manifest, cleanup_paths
from pipeline.speaker import (
    _merge_turns,
    _segment_from_words,
    assign_speakers_from_turns,
    find_overlap_regions,
    nudge_bridge_words,
    tag_overlapping,
)
from pipeline.text import clean_text

_WHISPER_WORKER  = Path(__file__).resolve().parent.parent / "whisper_worker.py"
_PYANNOTE_WORKER = Path(__file__).resolve().parent.parent / "pyannote_worker.py"

CHUNK_SECONDS = 10 * 60
LONG_AUDIO_THRESHOLD = 15 * 60
MIN_TURN_DURATION = 1.0


def _format_speaker_label(raw_label: str) -> str:
    m = re.search(r"(\d+)$", str(raw_label))
    return f"SPEAKER_{int(m.group(1)):02d}" if m else str(raw_label)


def _group_words_into_segments(words: list) -> list:
    if not words:
        return []

    def _make_seg(seg_id: int, seg_words: list, speaker) -> dict:
        lps = [w["avg_logprob"] for w in seg_words if "avg_logprob" in w]
        return {
            "id":                  seg_id,
            "start":               seg_words[0]["start"],
            "end":                 seg_words[-1]["end"],
            "text":                clean_text("".join(w.get("raw_token", w.get("word", "")) for w in seg_words)),
            "speaker":             speaker,
            "avg_logprob":         round(sum(lps) / len(lps), 4) if lps else 0.0,
            "boundary_confidence": float(seg_words[0].get("boundary_confidence", 1.0)),
        }

    segments = []
    current_words = [words[0]]
    curr_speaker  = words[0].get("speaker")

    for i in range(1, len(words)):
        w   = words[i]
        gap = w["start"] - words[i - 1]["end"]
        if w.get("speaker") != curr_speaker or gap > 1.2:
            segments.append(_make_seg(len(segments), current_words, curr_speaker))
            current_words, curr_speaker = [w], w.get("speaker")
        else:
            current_words.append(w)

    segments.append(_make_seg(len(segments), current_words, curr_speaker))
    return segments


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

    def _run_diarization() -> tuple[float, list, list, list]:
        diar_output = os.path.join(upload_dir, "fw_diar.json")
        t = time.perf_counter()
        subprocess.run([
            python, str(_PYANNOTE_WORKER),
            wav_path, str(num_speakers) if num_speakers else "None", diar_output, hf_token,
        ], check=True, env=env)
        diar_time = time.perf_counter() - t

        with open(diar_output) as f:
            diar_data = json.load(f)
        os.remove(diar_output)

        raw = [dict(turn) for turn in diar_data.get("raw_turns", diar_data["turns"])]
        merged = _merge_turns(raw)
        overlaps = diar_data.get("overlaps", find_overlap_regions(raw))
        return diar_time, raw, merged, overlaps

    # ------------------------------------------------------------------ #
    # Diarize-first path                                                  #
    # ------------------------------------------------------------------ #
    run_diarize_first = diarize_first and use_diarization and bool(hf_token)
    if run_diarize_first:
        diarization_time, raw_turns, merged_turns, overlap_regions = _run_diarization()

        manifest_path, temp_paths = build_turn_manifest(wav_path, merged_turns, upload_dir, "fw")
        asr_output = os.path.join(upload_dir, "fw_asr.json")
        try:
            subprocess.run(
                [python, str(_WHISPER_WORKER), manifest_path, model_id, asr_output],
                check=True, env=env,
            )
            with open(asr_output) as f:
                payload = json.load(f)
        finally:
            cleanup_paths(temp_paths + [asr_output])

        aggregated_words = payload.get("words", payload) if isinstance(payload, dict) else payload
        total_model_load = payload.get("model_load_time", 0.0) if isinstance(payload, dict) else 0.0
        transcription_time = payload.get("transcription_time", 0.0) if isinstance(payload, dict) else 0.0

        if progress_cb:
            progress_cb(1, 1)

        t = time.perf_counter()
        if segment_from_turns and merged_turns:
            all_segments = []
            used_word_idxs: set[int] = set()
            for turn in merged_turns:
                ts = float(turn.get("start", 0.0))
                te = float(turn.get("end", 0.0))
                spk = turn.get("speaker")
                part_words = []
                for idx, word in enumerate(aggregated_words):
                    if idx in used_word_idxs:
                        continue
                    if float(word.get("start", 0.0)) < te and float(word.get("end", 0.0)) > ts:
                        part_words.append(word)
                        used_word_idxs.add(idx)
                if not part_words:
                    continue
                seg = _segment_from_words(len(all_segments), part_words, spk)
                seg["start"] = ts
                seg["end"] = te
                all_segments.append(seg)
        else:
            all_segments = _group_words_into_segments(aggregated_words)
        handoff_time = time.perf_counter() - t

        if overlap_regions:
            tag_overlapping(aggregated_words, overlap_regions)
            tag_overlapping(all_segments, overlap_regions)

        if not all_segments:
            all_segments = [{
                "id": 0,
                "start": aggregated_words[0]["start"] if aggregated_words else 0.0,
                "end": aggregated_words[-1]["end"] if aggregated_words else 0.0,
                "text": clean_text(" ".join(w["word"] for w in aggregated_words)),
                "speaker": "SPEAKER_00",
            }]

        return {
            "segments":              all_segments,
            "text":                  " ".join(s["text"] for s in all_segments),
            "words":                 aggregated_words,
            "raw_turns":             raw_turns,
            "merged_turns":          merged_turns,
            "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": run_diarize_first},
            "transcription_time":    transcription_time,
            "model_load_time":       total_model_load,
            "diarization_time":      diarization_time,
            "handoff_time":          handoff_time,
            "chunk_extraction_time": 0.0,
        }

    # ------------------------------------------------------------------ #
    # ASR-first path (default when diarizing): single full-audio pass,    #
    # then pyannote, then post-hoc speaker assignment — preserves         #
    # continuous ASR context for best WER.                                #
    # ------------------------------------------------------------------ #
    if use_diarization and hf_token:
        diarization_time, raw_turns, merged_turns, overlap_regions = _run_diarization()

        asr_output = os.path.join(upload_dir, "fw_asr.json")
        subprocess.run(
            [python, str(_WHISPER_WORKER), wav_path, model_id, asr_output],
            check=True, env=env,
        )
        with open(asr_output) as f:
            payload = json.load(f)
        os.remove(asr_output)

        aggregated_words   = payload.get("words", [])
        total_model_load   = payload.get("model_load_time", 0.0)
        transcription_time = payload.get("transcription_time", 0.0)

        assign_speakers_from_turns(aggregated_words, merged_turns, onset_bias=onset_bias, smoothing=smoothing)
        nudge_bridge_words(aggregated_words, max_word_duration=0.45)

        if progress_cb:
            progress_cb(1, 1)

        t = time.perf_counter()
        if segment_from_turns and merged_turns:
            all_segments = []
            used_word_idxs: set[int] = set()
            for turn in merged_turns:
                ts = float(turn.get("start", 0.0))
                te = float(turn.get("end", 0.0))
                spk = turn.get("speaker")
                part_words = []
                for idx, word in enumerate(aggregated_words):
                    if idx in used_word_idxs:
                        continue
                    if float(word.get("start", 0.0)) < te and float(word.get("end", 0.0)) > ts:
                        part_words.append(word)
                        used_word_idxs.add(idx)
                if not part_words:
                    continue
                seg = _segment_from_words(len(all_segments), part_words, spk)
                seg["start"] = ts
                seg["end"] = te
                all_segments.append(seg)
        else:
            all_segments = _group_words_into_segments(aggregated_words)
        handoff_time = time.perf_counter() - t

        if overlap_regions:
            tag_overlapping(aggregated_words, overlap_regions)
            tag_overlapping(all_segments, overlap_regions)

        if not all_segments:
            all_segments = [{
                "id": 0,
                "start":   aggregated_words[0]["start"] if aggregated_words else 0.0,
                "end":     aggregated_words[-1]["end"]   if aggregated_words else 0.0,
                "text":    clean_text(" ".join(w["word"] for w in aggregated_words)),
                "speaker": "SPEAKER_00",
            }]

        return {
            "segments":              all_segments,
            "text":                  " ".join(s["text"] for s in all_segments),
            "words":                 aggregated_words,
            "raw_turns":             raw_turns,
            "merged_turns":          merged_turns,
            "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": False},
            "transcription_time":    transcription_time,
            "model_load_time":       total_model_load,
            "diarization_time":      diarization_time,
            "handoff_time":          handoff_time,
            "chunk_extraction_time": 0.0,
        }

    # ------------------------------------------------------------------ #
    # No-diarization: chunked ASR with rolling cross-chunk context         #
    # ------------------------------------------------------------------ #
    chunk_paths: list[tuple[str, float]] = []
    chunk_extraction_time = 0.0

    if audio_duration > LONG_AUDIO_THRESHOLD:
        print(f"Audio >{LONG_AUDIO_THRESHOLD//60}min — splitting into {CHUNK_SECONDS//60}-min chunks.")
        num_chunks = math.ceil(audio_duration / CHUNK_SECONDS)
        for i in range(num_chunks):
            start    = i * CHUNK_SECONDS
            duration = min(CHUNK_SECONDS, audio_duration - start)
            chunk_path = os.path.join(upload_dir, f"fw_chunk_{i:03d}.wav")
            t = time.perf_counter()
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-i", wav_path, "-ss", str(math.floor(start)), "-t", str(duration),
                "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-y", chunk_path,
            ], check=True)
            chunk_extraction_time += time.perf_counter() - t
            chunk_paths.append((chunk_path, float(start)))
    else:
        chunk_paths = [(wav_path, 0.0)]

    aggregated_words: list[dict] = []
    total_model_load_time = 0.0
    total_inference_time  = 0.0

    for idx, (chunk_path, offset) in enumerate(chunk_paths):
        print(f"ASR chunk {idx + 1}/{len(chunk_paths)}: {os.path.basename(chunk_path)}")
        words_tmp = os.path.join(upload_dir, f"fw_words_{idx}.json")

        # Pass last 50 words as rolling context to the next chunk
        initial_prompt = " ".join(w["word"] for w in aggregated_words[-50:]) if aggregated_words else ""
        cmd = [python, str(_WHISPER_WORKER), chunk_path, model_id, words_tmp]
        if initial_prompt:
            cmd.append(initial_prompt)
        subprocess.run(cmd, check=True, env=env)
        with open(words_tmp) as f:
            payload = json.load(f)
        os.remove(words_tmp)

        chunk_words = payload.get("words", payload) if isinstance(payload, dict) else payload
        total_model_load_time += payload.get("model_load_time", 0.0) if isinstance(payload, dict) else 0.0
        total_inference_time  += payload.get("transcription_time", 0.0) if isinstance(payload, dict) else 0.0

        for w in chunk_words:
            w["start"] = float(w.get("start", 0.0)) + offset
            w["end"]   = float(w.get("end",   0.0)) + offset
        aggregated_words.extend(chunk_words)

        gc.collect()
        if progress_cb:
            progress_cb(idx + 1, len(chunk_paths))

    for chunk_path, _ in chunk_paths:
        if chunk_path != wav_path and os.path.exists(chunk_path):
            os.remove(chunk_path)

    for w in aggregated_words:
        w["speaker"] = "SPEAKER_00"

    all_segments = _group_words_into_segments(aggregated_words)

    if not all_segments:
        all_segments = [{
            "id": 0,
            "start":   aggregated_words[0]["start"] if aggregated_words else 0.0,
            "end":     aggregated_words[-1]["end"]   if aggregated_words else 0.0,
            "text":    clean_text(" ".join(w["word"] for w in aggregated_words)),
            "speaker": "SPEAKER_00",
        }]

    return {
        "segments":              all_segments,
        "text":                  " ".join(s["text"] for s in all_segments),
        "words":                 aggregated_words,
        "raw_turns":             [],
        "merged_turns":          [],
        "handoff_params":        {"onset_bias": onset_bias, "smoothing": smoothing, "segment_from_turns": segment_from_turns, "diarize_first": False},
        "transcription_time":    total_inference_time,
        "model_load_time":       total_model_load_time,
        "diarization_time":      0.0,
        "handoff_time":          0.0,
        "chunk_extraction_time": chunk_extraction_time,
    }
