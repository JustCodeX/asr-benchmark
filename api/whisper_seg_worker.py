#!/usr/bin/env python3
"""Subprocess worker: openai-whisper segment-level transcription.

Mode 1 – single audio:
    python whisper_seg_worker.py <audio.wav> <model_size> <language> <output.json>

Mode 2 – manifest (diarize-first):
    python whisper_seg_worker.py <manifest.json> <model_size> <language> <output.json>
    Manifest: [{"wav": path, "offset": seconds, "speaker": "SPEAKER_00"}, ...]
    Model is loaded once; all turns transcribed with rolling context.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import sys
import json
import math
import time
import tempfile
import gc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _vad_prefilter(audio_path: str) -> tuple[str, list, float]:
    from pipeline.vad import trim_silence_to_wav
    t = time.perf_counter()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    regions = trim_silence_to_wav(audio_path, tmp.name)
    return tmp.name, regions, time.perf_counter() - t


def _detect_device() -> str:
    # Honour central device detection; MPS skipped — sparse buffers in openai-whisper
    # crash on MPS in the PyTorch versions used by the whisper-clean env
    env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if env == "cuda":
        return "cuda"
    if env in ("mps", "cpu"):
        return "cpu"
    # Fallback: detect locally
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _load_model(model_size: str):
    import whisper
    device = _detect_device()
    print(f"Loading Whisper {model_size} on {device}...")
    t = time.perf_counter()
    model = whisper.load_model(model_size, device=device)
    return model, time.perf_counter() - t


def _transcribe_audio(model, audio_path: str, language: str, initial_prompt: str = "") -> tuple[list, str, float]:
    t = time.perf_counter()
    kwargs = dict(language=language, fp16=False, beam_size=1, best_of=1)
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    result = model.transcribe(audio_path, **kwargs)

    segments = []
    for i, seg in enumerate(result.get("segments", [])):
        avg_lp    = float(seg.get("avg_logprob", 0.0))
        word_prob = min(1.0, max(0.0, math.exp(avg_lp)))
        segments.append({
            "id":               i,
            "start":            round(float(seg["start"]), 3),
            "end":              round(float(seg["end"]),   3),
            "text":             str(seg["text"]).strip(),
            "avg_logprob":      round(avg_lp, 4),
            "word_probability": round(word_prob, 4),
        })
    return segments, result.get("text", "").strip(), time.perf_counter() - t


def run(audio_path: str, model_size: str, language: str, output_json: str) -> None:
    try:
        trimmed_path, regions, vad_time = _vad_prefilter(audio_path)
        print(f"VAD pre-pass: {len(regions)} voiced region(s), {vad_time:.2f}s")
        asr_input = trimmed_path
    except Exception as exc:
        print(f"VAD pre-pass failed, using raw audio: {exc}")
        trimmed_path, regions, vad_time = "", [], 0.0
        asr_input = audio_path

    model, model_load_time = _load_model(model_size)
    print("Transcribing...")
    segments, text, transcription_time = _transcribe_audio(model, asr_input, language)

    if regions:
        from pipeline.vad import remap_timestamp
        for seg in segments:
            seg["start"] = round(remap_timestamp(seg["start"], regions), 3)
            seg["end"]   = round(remap_timestamp(seg["end"],   regions), 3)

    if trimmed_path and os.path.exists(trimmed_path):
        try:
            os.remove(trimmed_path)
        except Exception:
            pass

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"segments": segments, "text": text,
                   "model_load_time": model_load_time,
                   "transcription_time": transcription_time,
                   "vad_time": vad_time}, f, ensure_ascii=False)
    del model
    gc.collect()


def run_manifest(manifest_path: str, model_size: str, language: str, output_json: str) -> None:
    """Load model once, transcribe all speaker turns from manifest."""
    with open(manifest_path, encoding="utf-8") as f:
        turns = json.load(f)

    model, model_load_time = _load_model(model_size)

    all_segments: list = []
    last_texts: list[str] = []
    total_transcription_time = 0.0

    for i, turn in enumerate(turns):
        wav     = turn["wav"]
        offset  = float(turn.get("offset", 0.0))
        speaker = turn.get("speaker", "SPEAKER_00")
        initial_prompt = re.sub(r"<\|[^|]*\|>", "", " ".join(last_texts[-3:])).strip() if last_texts else ""

        print(f"  Turn {i+1}/{len(turns)}: {speaker} @ {offset:.1f}s")
        segments, text, t_inf = _transcribe_audio(model, wav, language, initial_prompt)
        total_transcription_time += t_inf

        if text:
            last_texts.append(text)

        for seg in segments:
            seg["start"]   += offset
            seg["end"]     += offset
            seg["speaker"] = speaker
            seg["id"]      = len(all_segments)
        all_segments.extend(segments)

    full_text = " ".join(s["text"] for s in all_segments).strip()
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"segments": all_segments, "text": full_text,
                   "model_load_time": model_load_time,
                   "transcription_time": total_transcription_time,
                   "vad_time": 0.0}, f, ensure_ascii=False)
    del model
    gc.collect()


if __name__ == "__main__":
    if sys.argv[1].endswith(".json"):
        run_manifest(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
