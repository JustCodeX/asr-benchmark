#!/usr/bin/env python3
"""Subprocess worker: stable-whisper transcription with word-level timestamps.

Mode 1 – single audio:
    python openai_whisper_worker.py <audio.wav> <model_size> <language> <output.json>

Mode 2 – manifest (diarize-first):
    python openai_whisper_worker.py <manifest.json> <model_size> <language> <output.json>
    Manifest: [{"wav": path, "offset": seconds, "speaker": "SPEAKER_00"}, ...]
    Model is loaded once; all turns transcribed with rolling context.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import json
import time
import gc


def _detect_device() -> tuple[str, bool]:
    # Honour central device detection; MPS skipped — sparse buffers in stable-whisper
    # crash on MPS in the PyTorch versions used by the whisper-clean env
    env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if env == "cuda":
        return "cuda", True
    if env in ("mps", "cpu"):
        return "cpu", False
    # Fallback: detect locally
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", True
    except Exception:
        pass
    return "cpu", False


def _load_model(model_size: str):
    import stable_whisper
    device, fp16 = _detect_device()
    print(f"Loading stable-whisper {model_size} on {device}...")
    t = time.perf_counter()
    model = stable_whisper.load_model(model_size, device=device)
    return model, fp16, time.perf_counter() - t


def _transcribe_audio(model, audio_path: str, language: str, fp16: bool, initial_prompt: str = "") -> tuple[list, str, float]:
    t = time.perf_counter()
    kwargs = dict(language=language, fp16=fp16, beam_size=1, best_of=1, vad=True)
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    result = model.transcribe(audio_path, **kwargs)
    words = []
    for seg in result.segments:
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        for w in seg.words:
            words.append({
                "start":       round(float(w.start), 3),
                "end":         round(float(w.end),   3),
                "word":        str(w.word).strip(),
                "raw_token":   str(w.word),
                "probability": float(getattr(w, "probability", 1.0)),
                "avg_logprob": avg_lp,
            })
    return words, result.text.strip(), time.perf_counter() - t


def run(audio_path: str, model_size: str, language: str, output_json: str) -> None:
    model, fp16, model_load_time = _load_model(model_size)
    print("Transcribing...")
    words, text, transcription_time = _transcribe_audio(model, audio_path, language, fp16)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"words": words, "text": text,
                   "model_load_time": model_load_time,
                   "transcription_time": transcription_time}, f, ensure_ascii=False)
    del model
    gc.collect()


def run_manifest(manifest_path: str, model_size: str, language: str, output_json: str) -> None:
    """Load model once, transcribe all speaker turns from manifest."""
    with open(manifest_path, encoding="utf-8") as f:
        turns = json.load(f)

    model, fp16, model_load_time = _load_model(model_size)

    all_words: list = []
    total_transcription_time = 0.0

    for i, turn in enumerate(turns):
        wav     = turn["wav"]
        offset  = float(turn.get("offset", 0.0))
        speaker = turn.get("speaker", "SPEAKER_00")
        initial_prompt = " ".join(w["word"] for w in all_words[-50:]) if all_words else ""

        print(f"  Turn {i+1}/{len(turns)}: {speaker} @ {offset:.1f}s")
        words, _, t_inf = _transcribe_audio(model, wav, language, fp16, initial_prompt)
        total_transcription_time += t_inf

        for w in words:
            w["start"]   += offset
            w["end"]     += offset
            w["speaker"] = speaker
        all_words.extend(words)

    full_text = " ".join(w["word"] for w in all_words).strip()
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"words": all_words, "text": full_text,
                   "model_load_time": model_load_time,
                   "transcription_time": total_transcription_time}, f, ensure_ascii=False)
    del model
    gc.collect()


if __name__ == "__main__":
    if sys.argv[1].endswith(".json"):
        run_manifest(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
