#!/usr/bin/env python3
"""CLI entry point — transcribe audio with any supported model + optional evaluation."""

import time
_SCRIPT_START = time.perf_counter()  # capture wall-clock time before any heavy imports

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))       # project root → pipeline/
sys.path.insert(0, str(Path(__file__).resolve().parent))              # cli/ → evaluate, save_transcript
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))  # api/ → pipelines/

import argparse
import json
import os
import subprocess
import tempfile
import time
from typing import cast
from huggingface_hub import get_token

import torch.multiprocessing as mp

from pipeline.audio import get_duration, to_wav
from pipeline.device import detect_device
from pipeline.resources import start_resource_tracker
from pipeline.model import DEFAULT_LANGUAGE
from pipeline.speaker import group_into_segments, nudge_bridge_words

from evaluate import (_parse_ground_truth_file, evaluate_result, load_ground_truth,
                      evaluate_emotions, evaluate_emotions_unified,
                      load_emotion_ground_truth)
from save_transcript import save_transcription_to_file

# ------------------------------------------------------------------
# Model registry — same as the server
# ------------------------------------------------------------------

MODEL_REGISTRY = {
    "parakeet-int8":     {"pipeline": "parakeet",       "model_id": "parakeet-tdt-0.6b-v3"},
    "parakeet-fp16":     {"pipeline": "parakeet",       "model_id": "grikdotnet/parakeet-tdt-0.6b-fp16"},
    "parakeet-fp32":     {"pipeline": "parakeet",       "model_id": "istupakov/parakeet-tdt-0.6b-v3-onnx"},
    "faster-whisper-de":    {"pipeline": "faster_whisper", "model_id": "TheChola/whisper-large-v3-turbo-german-faster-whisper"},
    "faster-whisper-de-v2": {"pipeline": "faster_whisper", "model_id": "bofenghuang/whisper-large-v2-cv11-german-ct2"},
    "faster-whisper-turbo": {"pipeline": "faster_whisper", "model_id": "deepdml/faster-whisper-large-v3-turbo-ct2"},
    "whisper-tiny":           {"pipeline": "whisper",         "model_id": "tiny"},
    "whisper-base":           {"pipeline": "whisper",         "model_id": "base"},
    "whisper-small":          {"pipeline": "whisper",         "model_id": "small"},
    "whisper-medium":         {"pipeline": "whisper",         "model_id": "medium"},
    "stable-whisper-tiny":    {"pipeline": "stable_whisper",  "model_id": "tiny"},
    "stable-whisper-base":    {"pipeline": "stable_whisper",  "model_id": "base"},
    "stable-whisper-small":   {"pipeline": "stable_whisper",  "model_id": "small"},
    "stable-whisper-medium":  {"pipeline": "stable_whisper",  "model_id": "medium"},
    # Approach 1: multi-task ASR + speech-emotion (emotion emitted per segment).
    "sensevoice-small":       {"pipeline": "sensevoice",      "model_id": "iic/SenseVoiceSmall"},
}

HF_TOKEN = os.environ.get("HF_TOKEN", "") or get_token()


# Resource tracking lives in pipeline/resources.py (shared with api/app.py).


def _progress(current: int, total: int) -> None:
    bar = "█" * current + "░" * (total - current)
    print(f"\r  [{bar}] chunk {current}/{total}", end="", flush=True)


def run() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe audio locally with Parakeet / FasterWhisper / Whisper + pyannote"
    )
    parser.add_argument("audio_file", help="Path to the audio file")
    parser.add_argument(
        "--model", default="faster-whisper-de",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to use (default: faster-whisper-de)"
    )
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument(
        "--num-speakers", type=int, default=None,
        help="Fixed speaker count for diarization. Default: auto-detect."
    )
    parser.add_argument("--diarize",    dest="diarize", action="store_true",  default=True)
    parser.add_argument("--no-diarize", dest="diarize", action="store_false")
    parser.add_argument("--ground-truth", default=None, help="Path to ground truth TXT/RTTM file")
    parser.add_argument("--response-format", default="text", choices=["text", "json"])
    parser.add_argument("--onset-bias", type=float, default=0.05, help="Onset bias (seconds) applied to diarization turns for handoff")
    parser.add_argument("--no-smoothing", dest="no_smoothing", action="store_true", default=False, help="Disable A B A smoothing during handoff")
    parser.add_argument("--segment-from-turns", dest="segment_from_turns", action="store_true", default=False, help="Build segments using diarization turns instead of word boundaries")
    parser.add_argument("--diarize-first", dest="diarize_first", action="store_true", default=False, help="Diarize before ASR: transcribe one clip per speaker turn instead of chunking the full audio")
    parser.add_argument("--emotion", default="none",
                        choices=["none", "text", "audio", "audio-dim", "fusion", "sensevoice"],
                        help="Optional speech-emotion recognition over the transcript segments "
                             "(modular, additive; default: none). text=German-Emotions XLM-R, "
                             "audio=wav2vec2 emo-DB (categorical), audio-dim=audeering MSP-Podcast "
                             "(arousal/dominance/valence), fusion=text-valence + audio-dim-arousal, "
                             "sensevoice=SenseVoice SER-only. Needs the 'emotion'/'sensevoice' env.")
    parser.add_argument("--emotion-min-conf", dest="emotion_min_conf", type=float, default=0.0,
                        help="Confidence gate for categorical emotion backends (text/audio/sensevoice): "
                             "labels below this top-probability become 'uncertain'. Default 0.0 = off.")
    args = parser.parse_args()

    cfg = MODEL_REGISTRY[args.model]

    device = detect_device()
    os.environ["TRANSCRIBE_DEVICE"] = device  # inherited by all subprocess workers

    print(f"\n{'='*50}")
    print(f"  Model:    {args.model}")
    print(f"  Pipeline: {cfg['pipeline']}")
    print(f"  Diarize:  {args.diarize}")
    print(f"  Device:   {device}")
    print(f"{'='*50}\n")

    audio_path = str(Path(args.audio_file).expanduser().resolve())

    # Start resource sampling here, before the pipeline modules are imported, so
    # the window covers everything `runtime` covers: module imports, WAV
    # conversion, ASR, diarization and the optional emotion step.
    #
    # It used to start after the WAV conversion and stop the moment transcribe()
    # returned. That window is a different fraction of runtime per pipeline —
    # the subprocess backends do their heavy lifting inside transcribe(), while
    # parakeet runs in-process and loads torch/pyannote/onnx during the import
    # above. Measured on a 28 s clip: 90% of runtime covered for
    # faster-whisper vs 28% for parakeet, which made their RAM/CPU columns
    # describe different things. Only interpreter startup and this file's own
    # top-level imports now sit outside; `window_s` reports the actual span.
    _res_stop, _res_stats, _res_thread = start_resource_tracker(device=device)

    from env_config import (FASTER_WHISPER_PYTHON, WHISPER_PYTHON, STABLE_WHISPER_PYTHON,
                            EMOTION_PYTHON, SENSEVOICE_PYTHON)

    print("Loading pipeline modules...")
    if cfg["pipeline"] == "parakeet":
        from pipelines.parakeet_pipeline import transcribe
    elif cfg["pipeline"] == "faster_whisper":
        from pipelines.faster_whisper_pipeline import transcribe
    elif cfg["pipeline"] == "stable_whisper":
        from pipelines.stable_whisper_pipeline import transcribe
    elif cfg["pipeline"] == "sensevoice":
        from pipelines.sensevoice_pipeline import transcribe
    else:
        from pipelines.whisper_pipeline import transcribe

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "input.wav")
        print("Converting to WAV...")
        t_pre = time.perf_counter()
        to_wav(audio_path, wav_path)
        preprocessing_time = time.perf_counter() - t_pre
        audio_duration = get_duration(wav_path)

        print("Running pipeline...")
        pipeline_kwargs = dict(
            wav_path=wav_path,
            model_id=cfg["model_id"],
            language=args.language,
            num_speakers=args.num_speakers if args.diarize else None,
            use_diarization=args.diarize,
            hf_token=HF_TOKEN,
            upload_dir=tmp,
            progress_cb=_progress,
            onset_bias=args.onset_bias,
            smoothing=not args.no_smoothing,
            segment_from_turns=args.segment_from_turns,
        )
        pipeline_kwargs["diarize_first"] = args.diarize_first
        if cfg["pipeline"] == "faster_whisper":
            pipeline_kwargs["python_bin"] = FASTER_WHISPER_PYTHON
        elif cfg["pipeline"] == "whisper":
            pipeline_kwargs["python_bin"] = WHISPER_PYTHON
        elif cfg["pipeline"] == "stable_whisper":
            pipeline_kwargs["python_bin"] = STABLE_WHISPER_PYTHON
        elif cfg["pipeline"] == "sensevoice":
            pipeline_kwargs["python_bin"] = SENSEVOICE_PYTHON

        result = transcribe(**pipeline_kwargs)
        print()  # newline after progress bar

        handoff_params = cast(dict, result.get("handoff_params", {}))
        skip_renudge = handoff_params.get("segment_from_turns", False) or handoff_params.get("diarize_first", False)
        if result.get("words") and not skip_renudge:
            nudge_bridge_words(result["words"], max_word_duration=0.45)
            result["segments"] = [dict(seg) for seg in group_into_segments(result["words"])]
            result["text"] = " ".join(seg["text"] for seg in result["segments"])

        # Optional, additive emotion step — runs here while wav_path + tmp are
        # still valid. Self-contained: on failure it leaves `result` untouched
        # (see pipeline/emotion). SenseVoice ASR already carries emotion, so the
        # post-step only adds value with --emotion on a non-sensevoice model.
        if args.emotion != "none":
            from pipeline.emotion import annotate_emotions
            emotion_python = SENSEVOICE_PYTHON if args.emotion == "sensevoice" else EMOTION_PYTHON
            print(f"Running emotion backend: {args.emotion} ...")
            annotate_emotions(result, wav_path, args.emotion,
                              python_bin=emotion_python, hf_token=HF_TOKEN, upload_dir=tmp,
                              min_conf=args.emotion_min_conf)

        # Stop sampling only now — the emotion backend is a subprocess like the
        # ASR workers and belongs in the RAM/CPU figures, but its cost used to
        # land in `runtime` while sitting outside the measured window.
        _res_stop.set()
        _res_thread.join(timeout=5.0)  # let the poll thread take its final sample + compute stats
        res = _res_stats[0]

        runtime = time.perf_counter() - _SCRIPT_START
        rtf = runtime / audio_duration if audio_duration > 0 else 0.0
        # The component times (preprocessing, model_load, etc.) sum to slightly less than runtime;
        # the gap is Python interpreter startup + top-level torch/pyannote imports.

    # Build TranscriptionResult-compatible dict for save/eval
    full_result = {
        "task":                  "transcribe",
        "language":              args.language,
        "model":                 args.model,
        "text":                  result.get("text", ""),
        "segments":              result.get("segments", []),
        "words":                 result.get("words", []),
        "raw_turns":             result.get("raw_turns", []),
        "merged_turns":          result.get("merged_turns", []),
        "handoff_params":        handoff_params,
        "audio_duration":        audio_duration,
        "audio_file":            audio_path,
        "runtime":               runtime,
        "total_rtf":             rtf,
        "transcription_time":    result.get("transcription_time", 0.0),
        "diarization_time":      result.get("diarization_time", 0.0),
        "handoff_time":          result.get("handoff_time", 0.0),
        "model_load_time":       result.get("model_load_time", 0.0),
        "chunk_extraction_time": result.get("chunk_extraction_time", 0.0),
        "preprocessing_time":    preprocessing_time,
        "peak_ram_mb":           res.peak_ram_mb,
        "avg_ram_mb":            res.avg_ram_mb,
        "peak_cpu_pct":          res.peak_cpu_pct,
        "avg_cpu_pct":           res.avg_cpu_pct,
        "peak_vram_mb":          res.peak_vram_mb,
        "cpu_count":             res.cpu_count,
        "res_window_s":          res.window_s,
        "diarization_enabled":   args.diarize,
        "emotion_backend":       result.get("emotion_backend"),
        "emotion_time":          result.get("emotion_time", 0.0),
        "emotion_model_load_time": result.get("emotion_model_load_time", 0.0),
    }

    # Optional evaluation
    if args.ground_truth:
        gt = _parse_ground_truth_file(Path(args.ground_truth).expanduser().resolve())
    else:
        gt = load_ground_truth(audio_path)

    metrics = evaluate_result(
        full_result,
        gt.get("text", ""),
        cast(list, gt.get("turns", [])),
    )
    full_result.update({
        "ground_truth":    gt.get("text", ""),
        "wer":             metrics["wer"],
        "cer":             metrics["cer"],
        "der":             metrics["der"],
        "der_raw":         metrics["der_raw"],
        "wder":            metrics["wder"],
        "wder_raw":        metrics["wder_raw"],
        "per_speaker_wer": metrics["per_speaker_wer"],
    })
    if "der_pyannote" in metrics:
        full_result["der_pyannote"] = metrics["der_pyannote"]

    # Optional emotion eval — modular: the emotion GT is consulted exclusively
    # when an emotion backend was requested. No flag → no emotion GT, no change.
    if args.emotion != "none":
        emo_gt = load_emotion_ground_truth(audio_path)
        full_result.update(evaluate_emotions(full_result, emo_gt["turns"]))
        full_result.update(evaluate_emotions_unified(full_result, emo_gt["turns"]))

    save_transcription_to_file(full_result)

    print(f"\n=== RESULTS ===")
    print(f"Model:   {args.model}")
    print(f"Runtime: {runtime:.2f}s  |  RTF: {rtf:.3f}")
    if gt.get("text") or gt.get("turns"):
        per_spk = metrics.get("per_speaker_wer", {})
        per_spk_str = "  ".join(f"{s}:{v:.3f}" for s, v in sorted(per_spk.items()))
        print(f"WER: {metrics['wer']:.3f}  CER: {metrics['cer']:.3f}"
              f"  DER: {metrics['der']:.3f}  DER(raw): {metrics['der_raw']:.3f}"
              f"  WDER: {metrics['wder']:.3f}  WDER(raw): {metrics['wder_raw']:.3f}")
        if per_spk_str:
            print(f"Per-speaker WER: {per_spk_str}")

    if full_result.get("emotion_n"):
        emo_line = (f"Emotion (vs GT): acc {full_result['emotion_accuracy']:.3f}"
                    f"  macro-F1 {full_result['emotion_macro_f1']:.3f}  (n={full_result['emotion_n']})")
        if "emotion_valence_acc" in full_result:
            emo_line += f"  valence {full_result['emotion_valence_acc']:.3f}"
        if "emotion_arousal_acc" in full_result:
            emo_line += f"  arousal {full_result['emotion_arousal_acc']:.3f}"
        print(emo_line)

    if full_result.get("emotion_n_unified"):
        uni_line = (f"Emotion (speaker-turn, fair): acc {full_result['emotion_accuracy_unified']:.3f}"
                    f"  macro-F1 {full_result['emotion_macro_f1_unified']:.3f}"
                    f"  (n={full_result['emotion_n_unified']})")
        if "emotion_valence_acc_unified" in full_result:
            uni_line += f"  valence {full_result['emotion_valence_acc_unified']:.3f}"
        if "emotion_arousal_acc_unified" in full_result:
            uni_line += f"  arousal {full_result['emotion_arousal_acc_unified']:.3f}"
        print(uni_line)

    if args.response_format == "json":
        print(json.dumps(full_result, indent=2))
    else:
        for seg in full_result["segments"]:
            spk = seg.get("speaker", "SPEAKER_00")
            print(f"[{spk}] [{seg.get('start',0):.1f}s] {seg.get('text','').strip()}")


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    run()
