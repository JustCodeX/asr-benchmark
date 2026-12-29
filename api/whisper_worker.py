#!/usr/bin/env python3
"""FasterWhisper subprocess worker.

Mode 1 – single audio:
    python whisper_worker.py <audio.wav> <model_id> <output.json> [initial_prompt]

Mode 2 – manifest (diarize-first):
    python whisper_worker.py <manifest.json> <model_id> <output.json>
    Manifest: [{"wav": path, "offset": seconds, "speaker": "SPEAKER_00"}, ...]
    Model is loaded once; all turns are transcribed sequentially with rolling context.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import json
import gc
import time

from faster_whisper import WhisperModel


def _detect_device() -> tuple[str, str]:
    # Honour central device detection; CTranslate2 has no MPS backend so map mps→cpu
    env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if env == "cuda":
        return "cuda", "float16"
    if env in ("mps", "cpu"):
        return "cpu", "int8"
    # Fallback: detect locally
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def _load_model(model_id: str) -> tuple[WhisperModel, float]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        try:
            from huggingface_hub import login
            login(token=token, add_to_git_credential=False)
        except Exception:
            pass

    device, compute_type = _detect_device()
    print(f"Loading FasterWhisper {model_id} on {device} ({compute_type})...")
    t = time.perf_counter()
    try:
        model = WhisperModel(model_id, device=device, compute_type=compute_type, cpu_threads=4)
    except Exception:
        print(f"{compute_type} not supported, falling back to float32")
        model = WhisperModel(model_id, device=device, compute_type="float32", cpu_threads=4)
    return model, time.perf_counter() - t


def _transcribe_audio(model: WhisperModel, audio_path: str, initial_prompt: str = "") -> tuple[list, float]:
    t = time.perf_counter()
    segments_gen, info = model.transcribe(
        audio_path,
        word_timestamps=True,
        language="de",
        beam_size=1,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=300),
        initial_prompt=initial_prompt or None,
    )
    words = []
    last_report = 0.0
    total_duration = float(getattr(info, "duration", 0.0) or 0.0)
    for seg in segments_gen:
        if getattr(seg, "words", None):
            avg_lp = float(getattr(seg, "avg_logprob", 0.0))
            for word in seg.words:
                words.append({
                    "start":       float(word.start),
                    "end":         float(word.end),
                    "word":        word.word.strip(),
                    "raw_token":   word.word,
                    "probability": float(getattr(word, "probability", 1.0)),
                    "avg_logprob": avg_lp,
                })
        progress = getattr(seg, "end", last_report)
        if progress and (progress - last_report) >= 30.0:
            total_str = f"/{int(total_duration)}s" if total_duration else ""
            print(f"  ASR progress: ~{int(progress)}s{total_str}")
            last_report = progress
    return words, time.perf_counter() - t


def run_transcription(audio_path: str, model_id: str, output_json: str, initial_prompt: str = "") -> None:
    model, model_load_time = _load_model(model_id)
    print("Transcribing (streaming segments)...")
    words, transcription_time = _transcribe_audio(model, audio_path, initial_prompt)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"words": words, "model_load_time": model_load_time,
                   "transcription_time": transcription_time}, f, ensure_ascii=False)
    del model
    gc.collect()


def run_manifest(manifest_path: str, model_id: str, output_json: str) -> None:
    """Load model once, transcribe all speaker turns from manifest."""
    with open(manifest_path, encoding="utf-8") as f:
        turns = json.load(f)

    model, model_load_time = _load_model(model_id)

    all_words: list = []
    total_transcription_time = 0.0

    for i, turn in enumerate(turns):
        wav      = turn["wav"]
        offset   = float(turn.get("offset", 0.0))
        speaker  = turn.get("speaker", "SPEAKER_00")

        # Rolling context: last 50 words from previous turns
        initial_prompt = " ".join(w["word"] for w in all_words[-50:]) if all_words else ""

        print(f"  Turn {i+1}/{len(turns)}: {speaker} @ {offset:.1f}s")
        words, t_inf = _transcribe_audio(model, wav, initial_prompt)
        total_transcription_time += t_inf

        for w in words:
            w["start"]   += offset
            w["end"]     += offset
            w["speaker"] = speaker
        all_words.extend(words)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"words": all_words, "model_load_time": model_load_time,
                   "transcription_time": total_transcription_time}, f, ensure_ascii=False)
    del model
    gc.collect()


if __name__ == "__main__":
    if sys.argv[1].endswith(".json"):
        run_manifest(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        initial_prompt = sys.argv[4] if len(sys.argv) > 4 else ""
        run_transcription(sys.argv[1], sys.argv[2], sys.argv[3], initial_prompt)
