"""Parakeet ONNX pipeline.

Two speaker-handoff architectures, selectable via `diarize_first`:

- ASR-first (default): transcribe full audio (chunked for long files), then run
  pyannote in-process on full audio, then assign speakers post-hoc via
  word-level majority vote. Keeps every word — including ones that fall in
  pyannote's inter-turn gaps — at the cost of needing a majority-vote handoff.
- Diarize-first: run pyannote first, then transcribe one clip per merged
  speaker turn and tag its words with that turn's speaker directly. Gives the
  model clean single-speaker audio per clip (no handoff heuristics needed),
  but any word that falls in a gap between turns is never transcribed. Turns
  that overlap each other (genuine cross-talk) are grouped into one clip and
  transcribed together in full context, then speakers are assigned post-hoc —
  a clip boundary cut through overlapping speech otherwise garbles both sides
  and can duplicate words.

When diarization is disabled: chunked ASR only (ASR-first path, no diarization).
"""
import sys
import gc
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch

from pipeline.audio import detect_silence, extract_chunk, find_split_points, get_duration, SILENCE_SEARCH_WINDOW
from pipeline.diarizer import get_cached_pipeline, load_pipeline, release_pipeline
from pipeline.model import get_model
from pipeline.speaker import (
    _merge_turns, assign_speakers_from_turns, diarization_to_turns,
    find_overlap_regions, group_into_segments, tag_overlapping,
)
from pipeline.speaker import _segment_from_words, nudge_bridge_words
from pipeline.text import clean_text
from pipeline.transcriber import transcribe_words

CHUNK_DURATION_S = 90.0
CHUNK_OVERLAP_S  = 0.75   # extra audio fed to the model on each side of a chunk —
                          # gives it phonetic context across the cut (avoids cold-start
                          # language drift) and lets it see boundary-spanning words whole
                          # (silence-based cut points sometimes land mid-word)

MIN_TURN_CLIP_S = 1.0     # floor on extracted clip length in diarize-first mode — short
                          # backchannel turns ("Mhm", "Ja", <100ms) starve the ASR
                          # preprocessor's per-clip variance normalisation (it divides by
                          # frame_count - 1, which hits 0 on ultra-short clips → NaNs) and
                          # give the model no phonetic context. Pad symmetrically up to
                          # this floor and dedupe by midpoint, like CHUNK_OVERLAP_S does.


def _run_diarization(wav_path: str, num_speakers: Optional[int], hf_token: str):
    """Run pyannote on the full audio in-process, then release it from RAM.

    Returns (diarization_time, raw_turns, merged_turns, overlap_regions). Shared
    between the ASR-first (post-hoc) and diarize-first (up-front) code paths so
    both measure and serialize diarization identically.
    """
    os.environ.setdefault("HF_TOKEN", hf_token)
    try:
        pipeline = get_cached_pipeline()
    except RuntimeError:
        pipeline = load_pipeline()

    print("Diarizing...")
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    t = time.perf_counter()
    diarization_result = pipeline(wav_path, **kwargs)
    diarization_time = time.perf_counter() - t

    release_pipeline(pipeline)
    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    raw_turns       = diarization_to_turns(diarization_result)
    overlap_regions = find_overlap_regions(raw_turns)
    merged_turns    = _merge_turns(raw_turns)
    return diarization_time, raw_turns, merged_turns, overlap_regions


REDUNDANT_OVERLAP_FRACTION = 0.6  # drop a turn if more than this fraction of its own
                                  # span is covered by another, different-speaker turn


def _drop_redundant_turns(turns: list, threshold: float = REDUNDANT_OVERLAP_FRACTION) -> list:
    """Filter out turns that are mostly cross-talk fragments of another turn.

    Pyannote sometimes emits brief same-region turns for a different speaker
    nested inside (or heavily overlapping) a longer turn — e.g. an 84ms
    "SPEAKER_00" blip fully contained in a 1.6s "SPEAKER_01" turn. Transcribing
    such a fragment as its own clip just re-hears audio another turn already
    covers, producing a near-duplicate (and usually garbled) segment under the
    wrong speaker. Drop any turn whose own span is mostly (> threshold) covered
    by a different-speaker turn; keep turns that merely graze a neighbour at
    their boundary (those are genuine distinct utterances with brief cross-talk).
    """
    kept = []
    for turn in turns:
        t_start, t_end = float(turn["start"]), float(turn["end"])
        t_dur = t_end - t_start
        if t_dur <= 0.0:
            continue
        covered = 0.0
        for other in turns:
            if other is turn or other["speaker"] == turn["speaker"]:
                continue
            o_start, o_end = float(other["start"]), float(other["end"])
            ov = min(t_end, o_end) - max(t_start, o_start)
            if ov > 0.0:
                covered += ov
        if (covered / t_dur) <= threshold:
            kept.append(turn)
    return kept


def _cluster_overlapping_turns(turns: list) -> list:
    """Group time-overlapping turns into clusters.

    Sorted by start, a turn joins the running cluster when it begins before the
    cluster's max end so far (it overlaps something already inside), otherwise it
    opens a new cluster. A singleton cluster is a turn with no cross-talk — it
    gets its own clean clip with the speaker known a priori. A multi-turn cluster
    is a genuine overlap region: cutting a clip boundary through it garbles both
    sides, so the whole span is transcribed once in context and speakers are
    assigned to the resulting words post-hoc.
    """
    if not turns:
        return []
    ordered = sorted(turns, key=lambda t: float(t["start"]))
    clusters = [[ordered[0]]]
    cluster_end = float(ordered[0]["end"])
    for turn in ordered[1:]:
        if float(turn["start"]) < cluster_end:
            clusters[-1].append(turn)
            cluster_end = max(cluster_end, float(turn["end"]))
        else:
            clusters.append([turn])
            cluster_end = float(turn["end"])
    return clusters


def _transcribe_span(
    model,
    wav_path: str,
    upload_dir: str,
    clip_idx: int,
    nominal_start: float,
    nominal_end: float,
    audio_duration: float,
    context_pad_s: float = 0.0,
) -> tuple[list, float, float]:
    """Extract [nominal_start, nominal_end], transcribe it, return its words.

    Spans are padded symmetrically by the larger of (a) whatever it takes to
    reach MIN_TURN_CLIP_S — so the ASR preprocessor has enough frames to
    normalise — and (b) context_pad_s, extra audio on both sides that lets the
    model hear the words that count in full context (used for overlap clips,
    where a cold cross-talk start/end otherwise decodes badly). Words pulled in
    by padding are dropped by midpoint so the span owns exactly its nominal range
    (mirrors the ASR-first chunk dedupe); any boundary word re-heard by an
    adjacent clip is removed later by _dedup_boundary_words. Returns
    (words_in_absolute_time, extract_seconds, transcribe_seconds).
    """
    floor_pad = max(0.0, MIN_TURN_CLIP_S - (nominal_end - nominal_start)) / 2.0
    pad = max(floor_pad, context_pad_s)
    clip_start = max(0.0, nominal_start - pad)
    clip_end   = min(audio_duration, nominal_end + pad)

    clip_path = os.path.join(upload_dir, f"pk_turn_{clip_idx}.wav")
    t0 = time.perf_counter()
    extract_chunk(wav_path, clip_path, clip_start, clip_end - clip_start)
    extract_dt = time.perf_counter() - t0

    t0 = time.perf_counter()
    words = transcribe_words(model, clip_path)
    transcribe_dt = time.perf_counter() - t0

    for w in words:
        w["start"] += clip_start
        w["end"]   += clip_start

    if clip_start < nominal_start or clip_end > nominal_end:
        # Padding may have pulled in a sliver of a neighbouring turn — keep only
        # words whose midpoint falls in this span's nominal range.
        words = [
            w for w in words
            if nominal_start <= (w["start"] + w["end"]) / 2.0 < nominal_end
        ]

    if os.path.exists(clip_path):
        os.remove(clip_path)
    return words, extract_dt, transcribe_dt


def _norm_word(text: str) -> str:
    return re.sub(r"[^\w]", "", str(text), flags=re.UNICODE).lower()


def _dedup_boundary_words(words: list, max_gap: float = 0.15) -> list:
    """Remove a word re-heard by two adjacent clips at a turn boundary.

    A word spoken once can be transcribed twice when a diarization turn boundary
    falls inside it: the overlap-cluster clip and the neighbouring clean-turn
    clip each catch a copy, landing on opposite sides of the boundary under
    different speakers. Two same-text words at (nearly) the same instant but
    different speakers can't both be real, so keep the later (clean-turn) copy
    and drop the earlier. Same-speaker repeats ("ja ja") are left untouched.
    """
    if not words:
        return words
    ordered = sorted(words, key=lambda w: (float(w["start"]), float(w["end"])))
    drop: set[int] = set()
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        a_txt = _norm_word(a.get("word", ""))
        if not a_txt or a_txt != _norm_word(b.get("word", "")):
            continue
        overlap = min(float(a["end"]), float(b["end"])) - max(float(a["start"]), float(b["start"]))
        gap     = float(b["start"]) - float(a["end"])
        if (overlap > 0.0 or gap <= max_gap) and a.get("speaker") != b.get("speaker"):
            drop.add(i)
    return [w for idx, w in enumerate(ordered) if idx not in drop]


def transcribe(
    wav_path: str,
    model_id: str,
    language: str = "de",
    num_speakers: Optional[int] = None,
    use_diarization: bool = True,
    hf_token: str = "",
    upload_dir: str = "",
    progress_cb: Optional[Callable[[int, int], None]] = None,
    python_bin: Optional[str] = None,  # kept for API compatibility, unused here
    onset_bias: Optional[float] = None,
    smoothing: bool = False,
    segment_from_turns: bool = False,
    diarize_first: bool = False,
) -> dict:
    audio_duration = get_duration(wav_path)

    # --- Load ASR model ---
    t = time.perf_counter()
    model = get_model(model_id)
    model_load_time = time.perf_counter() - t

    diarization_time      = 0.0
    transcription_time    = 0.0
    chunk_extraction_time = 0.0
    raw_turns:       list = []
    merged_turns:    list = []
    overlap_regions: list = []
    all_words:       list = []

    run_diarize_first = diarize_first and use_diarization and bool(hf_token)

    if run_diarize_first:
        # --- Diarize first: pyannote runs on the full audio up front ---
        diarization_time, raw_turns, merged_turns, overlap_regions = _run_diarization(
            wav_path, num_speakers, hf_token,
        )

        # --- ASR: one clip per turn-cluster ---
        # Clean (non-overlapping) turns each get their own clip with the speaker
        # known a priori. Turns that overlap in time are grouped and transcribed
        # together as one clip so the model hears cross-talk in full context
        # instead of two boundary-cut fragments, then assigned speakers post-hoc.
        turns    = _drop_redundant_turns(merged_turns)
        clusters = _cluster_overlapping_turns(turns)
        for c_i, cluster in enumerate(clusters):
            if len(cluster) == 1:
                turn = cluster[0]
                words, e_dt, t_dt = _transcribe_span(
                    model, wav_path, upload_dir, c_i,
                    float(turn["start"]), float(turn["end"]), audio_duration,
                )
                for w in words:
                    w["speaker"] = turn["speaker"]
            else:
                # Genuine cross-talk: transcribe the whole overlap span once,
                # then hand the words back to their speakers by overlap vote.
                c_start = min(float(t["start"]) for t in cluster)
                c_end   = max(float(t["end"])   for t in cluster)
                words, e_dt, t_dt = _transcribe_span(
                    model, wav_path, upload_dir, c_i,
                    c_start, c_end, audio_duration,
                    context_pad_s=CHUNK_OVERLAP_S,
                )
                assign_speakers_from_turns(
                    words, cluster, onset_bias=onset_bias, smoothing=smoothing,
                )

            chunk_extraction_time += e_dt
            transcription_time    += t_dt
            all_words.extend(words)

            if progress_cb:
                progress_cb(c_i + 1, len(clusters))

        # An overlap clip and the next clean turn can each transcribe a word the
        # diarization boundary cut through — drop the redundant copy.
        all_words = _dedup_boundary_words(all_words)
    else:
        # --- ASR-first: transcribe full audio (chunked for long files) ---
        split_points = []
        if audio_duration > CHUNK_DURATION_S:
            silence_points = detect_silence(wav_path, total_duration=audio_duration)
            if silence_points:
                split_points = find_split_points(
                    audio_duration, CHUNK_DURATION_S, silence_points,
                    search_window=SILENCE_SEARCH_WINDOW,
                )

        boundaries = [0.0] + split_points + [audio_duration]
        num_chunks = len(boundaries) - 1

        for i in range(num_chunks):
            nominal_start = boundaries[i]
            nominal_end   = boundaries[i + 1]

            # Pad the extracted audio beyond the nominal boundaries so the model has
            # context across the cut and sees any boundary-spanning word in full.
            pad_start = max(0.0, nominal_start - CHUNK_OVERLAP_S)
            pad_end   = min(audio_duration, nominal_end + CHUNK_OVERLAP_S)

            if num_chunks > 1:
                chunk_path = os.path.join(upload_dir, f"pk_chunk_{i}.wav")
                t = time.perf_counter()
                extract_chunk(wav_path, chunk_path, pad_start, pad_end - pad_start)
                chunk_extraction_time += time.perf_counter() - t
                chunk_wav = chunk_path
            else:
                chunk_wav = wav_path

            t = time.perf_counter()
            words = transcribe_words(model, chunk_wav)
            transcription_time += time.perf_counter() - t

            for w in words:
                w["start"] += pad_start
                w["end"]   += pad_start

            if num_chunks > 1:
                # Each chunk now overlaps its neighbours, so a boundary-spanning word is
                # transcribed whole by both. Assign every word to exactly one chunk by its
                # midpoint against the *nominal* (non-overlapping) boundaries — this dedupes
                # cleanly while keeping the complete version of the word.
                words = [
                    w for w in words
                    if not (
                        (w["start"] + w["end"]) / 2.0 < nominal_start
                        or ((w["start"] + w["end"]) / 2.0 >= nominal_end and i < num_chunks - 1)
                    )
                ]
            all_words.extend(words)

            if num_chunks > 1 and os.path.exists(chunk_wav):
                os.remove(chunk_wav)

            if progress_cb:
                progress_cb(i + 1, num_chunks)

        # --- Diarization (post-ASR) ---
        if use_diarization and hf_token:
            diarization_time, raw_turns, merged_turns, overlap_regions = _run_diarization(
                wav_path, num_speakers, hf_token,
            )
            assign_speakers_from_turns(all_words, merged_turns, onset_bias=onset_bias, smoothing=smoothing)
            nudge_bridge_words(all_words, max_word_duration=0.45)
        else:
            for w in all_words:
                w["speaker"] = "SPEAKER_00"

    # --- Group words into segments ---
    t = time.perf_counter()
    # Build segments from words, or optionally use diarization turns for segment boundaries
    if segment_from_turns and merged_turns:
        all_segments = []
        used_word_idxs: set[int] = set()
        for i, turn in enumerate(merged_turns):
            ts = float(turn.get('start', 0.0))
            te = float(turn.get('end', 0.0))
            spk = turn.get('speaker')
            # collect words overlapping this turn that have not already been consumed by an earlier turn
            part_words = []
            for idx, w in enumerate(all_words):
                if idx in used_word_idxs:
                    continue
                if float(w.get('start', 0.0)) < te and float(w.get('end', 0.0)) > ts:
                    part_words.append(w)
                    used_word_idxs.add(idx)
            if not part_words:
                continue
            seg = _segment_from_words(len(all_segments), part_words, spk)
            seg['start'] = ts
            seg['end'] = te
            all_segments.append(seg)
    else:
        all_segments = [dict(s) for s in group_into_segments(all_words)]
    handoff_time = time.perf_counter() - t

    if overlap_regions:
        tag_overlapping(all_words, overlap_regions)
        tag_overlapping(all_segments, overlap_regions)

    handoff_params = {
        'onset_bias': onset_bias,
        'smoothing': smoothing,
        'segment_from_turns': segment_from_turns,
        'diarize_first': run_diarize_first,
    }

    if not all_segments:
        all_segments = [{
            "id": 0,
            "start":   all_words[0]["start"] if all_words else 0.0,
            "end":     all_words[-1]["end"]   if all_words else 0.0,
            "text":    clean_text(" ".join(w["word"] for w in all_words)),
            "speaker": "SPEAKER_00",
        }]

    return {
        "segments":              all_segments,
        "text":                  " ".join(str(s["text"]) for s in all_segments),
        "words":                 all_words,
        "raw_turns":             raw_turns,
        "merged_turns":          merged_turns,
        "handoff_params":        handoff_params,
        "transcription_time":    transcription_time,
        "diarization_time":      diarization_time,
        "handoff_time":          handoff_time,
        "chunk_extraction_time": chunk_extraction_time,
        "model_load_time":       model_load_time,
    }
