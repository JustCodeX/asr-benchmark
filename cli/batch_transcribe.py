#!/usr/bin/env python3
"""Batch-transcribe several audio files and export TXT / MD / HTML / PDF each.

Same pipeline as cli/transcribe.py (identical model registry, handoff and
re-grouping), but geared at unattended runs: one file after the other, a crash
in one file does not stop the batch, and finished files are skipped on a re-run.
The raw result of every file is kept as JSON under ``<outdir>/raw/`` so the four
output formats can be rebuilt later (``--reexport``) without transcribing again.

  python cli/batch_transcribe.py AUDIO... --outdir DIR [--model faster-whisper-de]
"""
import time
_SCRIPT_START = time.perf_counter()

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))       # project root → pipeline/
sys.path.insert(0, str(Path(__file__).resolve().parent))              # cli/ → save_transcript, export_transcript
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))  # api/ → pipelines/

import argparse
import json
import os
import tempfile
import traceback
from datetime import datetime

import torch.multiprocessing as mp
from huggingface_hub import get_token

from pipeline.audio import get_duration, to_wav
from pipeline.device import detect_device
from pipeline.model import DEFAULT_LANGUAGE
from pipeline.resources import start_resource_tracker
from pipeline.speaker import group_into_segments, nudge_bridge_words

from export_transcript import FORMATS, export, hms
from transcribe import MODEL_REGISTRY

HF_TOKEN = os.environ.get("HF_TOKEN", "") or get_token() or ""


def _progress(current: int, total: int) -> None:
    bar = "█" * current + "░" * (total - current)
    print(f"\r  [{bar}] chunk {current}/{total}", end="", flush=True)


def _load_pipeline(pipeline_name: str):
    if pipeline_name == "parakeet":
        from pipelines.parakeet_pipeline import transcribe
    elif pipeline_name == "faster_whisper":
        from pipelines.faster_whisper_pipeline import transcribe
    elif pipeline_name == "stable_whisper":
        from pipelines.stable_whisper_pipeline import transcribe
    elif pipeline_name == "sensevoice":
        from pipelines.sensevoice_pipeline import transcribe
    else:
        from pipelines.whisper_pipeline import transcribe
    return transcribe


def transcribe_file(audio_path: Path, args, device: str) -> dict:
    """Run the pipeline on one file and return a serialisable result dict."""
    from env_config import (FASTER_WHISPER_PYTHON, WHISPER_PYTHON, STABLE_WHISPER_PYTHON,
                            EMOTION_PYTHON, SENSEVOICE_PYTHON)

    cfg = MODEL_REGISTRY[args.model]
    transcribe = _load_pipeline(cfg["pipeline"])
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "input.wav")
        print("  Konvertiere nach WAV ...", flush=True)
        t_pre = time.perf_counter()
        to_wav(str(audio_path), wav_path)
        preprocessing_time = time.perf_counter() - t_pre
        audio_duration = get_duration(wav_path)

        _res_stop, _res_stats, _res_thread = start_resource_tracker(device=device)
        print(f"  Pipeline läuft ({hms(audio_duration)} Audio) ...", flush=True)

        pipeline_kwargs = dict(
            wav_path=wav_path,
            model_id=cfg["model_id"],
            language=args.language,
            num_speakers=args.num_speakers,
            use_diarization=True,
            hf_token=HF_TOKEN,
            upload_dir=tmp,
            progress_cb=_progress,
            onset_bias=args.onset_bias,
            smoothing=True,
            segment_from_turns=False,
            diarize_first=args.diarize_first,
        )
        if cfg["pipeline"] == "faster_whisper":
            pipeline_kwargs["python_bin"] = FASTER_WHISPER_PYTHON
        elif cfg["pipeline"] == "whisper":
            pipeline_kwargs["python_bin"] = WHISPER_PYTHON
        elif cfg["pipeline"] == "stable_whisper":
            pipeline_kwargs["python_bin"] = STABLE_WHISPER_PYTHON
        elif cfg["pipeline"] == "sensevoice":
            pipeline_kwargs["python_bin"] = SENSEVOICE_PYTHON

        result = transcribe(**pipeline_kwargs)
        _res_stop.set()
        _res_thread.join(timeout=2.0)
        res = _res_stats[0]
        print()  # newline after the progress bar

        # Same post-step as cli/transcribe.py: re-nudge bridge words and rebuild
        # segments from words (skipped where the pipeline already segmented by turn).
        handoff_params = result.get("handoff_params", {})
        skip_renudge = handoff_params.get("segment_from_turns", False) or handoff_params.get("diarize_first", False)
        if result.get("words") and not skip_renudge:
            nudge_bridge_words(result["words"], max_word_duration=0.45)
            result["segments"] = [dict(seg) for seg in group_into_segments(result["words"])]
            result["text"] = " ".join(seg["text"] for seg in result["segments"])

        if args.emotion != "none":
            from pipeline.emotion import annotate_emotions
            emotion_python = SENSEVOICE_PYTHON if args.emotion == "sensevoice" else EMOTION_PYTHON
            print(f"  Emotionslayer: {args.emotion} ...", flush=True)
            annotate_emotions(result, wav_path, args.emotion, python_bin=emotion_python,
                              hf_token=HF_TOKEN, upload_dir=tmp, min_conf=args.emotion_min_conf)

    runtime = time.perf_counter() - t_start
    return {
        "task":                  "transcribe",
        "language":              args.language,
        "model":                 args.model,
        "model_id":              cfg["model_id"],
        "device":                device,
        "created_at":            datetime.now().strftime("%d.%m.%Y %H:%M"),
        "text":                  result.get("text", ""),
        "segments":              result.get("segments", []),
        "words":                 result.get("words", []),
        "raw_turns":             result.get("raw_turns", []),
        "merged_turns":          result.get("merged_turns", []),
        "handoff_params":        handoff_params,
        "audio_duration":        audio_duration,
        "audio_file":            str(audio_path),
        "runtime":               runtime,
        "total_rtf":             runtime / audio_duration if audio_duration > 0 else 0.0,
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
        "emotion_backend":       result.get("emotion_backend"),
        "emotion_time":          result.get("emotion_time", 0.0),
    }


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_files", nargs="+", help="Audiodateien")
    parser.add_argument("--outdir", required=True, help="Zielordner für die Transkripte")
    parser.add_argument("--model", default="faster-whisper-de", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="Feste Sprecherzahl. Default: automatisch erkennen.")
    parser.add_argument("--diarize-first", dest="diarize_first", action="store_true", default=False,
                        help="Erst diarisieren, dann pro Sprecher-Turn transkribieren (Default: ASR-first)")
    parser.add_argument("--onset-bias", type=float, default=0.05)
    parser.add_argument("--emotion", default="none",
                        choices=["none", "text", "audio", "audio-dim", "fusion", "sensevoice"])
    parser.add_argument("--emotion-min-conf", dest="emotion_min_conf", type=float, default=0.0)
    parser.add_argument("--formats", default=",".join(FORMATS),
                        help=f"Kommaliste aus {', '.join(FORMATS)} (Default: alle)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Bereits vorhandene Transkripte neu erzeugen")
    parser.add_argument("--reexport", action="store_true",
                        help="Nicht transkribieren — Ausgaben aus <outdir>/raw/*.json neu bauen")
    args = parser.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    unknown = [f for f in formats if f not in FORMATS]
    if unknown:
        parser.error(f"Unbekanntes Format: {', '.join(unknown)} (erlaubt: {', '.join(FORMATS)})")

    outdir  = Path(args.outdir).expanduser().resolve()
    raw_dir = outdir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    device = detect_device()
    os.environ["TRANSCRIBE_DEVICE"] = device  # inherited by all worker subprocesses

    files = [Path(f).expanduser().resolve() for f in args.audio_files]
    print("=" * 66)
    print(f"  Modell:   {args.model} ({MODEL_REGISTRY[args.model]['model_id']})")
    print(f"  Modus:    {'diarize-first' if args.diarize_first else 'asr-first'} + pyannote")
    print(f"  Device:   {device}")
    print(f"  Formate:  {', '.join(formats)}")
    print(f"  Ziel:     {outdir}")
    print(f"  Dateien:  {len(files)}")
    print("=" * 66, flush=True)

    if not HF_TOKEN:
        print("! Kein HF_TOKEN gefunden — die Diarisierung (pyannote) wird fehlschlagen.\n"
              "  huggingface-cli login  oder  HF_TOKEN=... setzen.", flush=True)

    done, skipped, failed = [], [], []
    for idx, audio in enumerate(files, 1):
        stem = audio.stem
        print(f"\n[{idx}/{len(files)}] {audio.name}", flush=True)

        if not audio.exists():
            print("  ! Datei nicht gefunden — übersprungen")
            failed.append((audio.name, "Datei nicht gefunden"))
            continue

        targets = [outdir / f"{stem}.{fmt}" for fmt in formats]
        if not args.overwrite and all(t.exists() for t in targets):
            print("  → bereits vorhanden, übersprungen (--overwrite erzwingt neu)")
            skipped.append(audio.name)
            continue

        json_path = raw_dir / f"{stem}.json"
        try:
            if args.reexport:
                if not json_path.exists():
                    print(f"  ! Kein Roh-JSON unter {json_path.name} — übersprungen")
                    failed.append((audio.name, "kein Roh-JSON für --reexport"))
                    continue
                result = json.loads(json_path.read_text(encoding="utf-8"))
            else:
                result = transcribe_file(audio, args, device)
                json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

            written = export(result, outdir, stem, formats)
            rtf = float(result.get("total_rtf", 0.0))
            print(f"  ✓ {len(result.get('segments', []))} Segmente, "
                  f"{len({s.get('speaker') for s in result.get('segments', [])})} Sprecher"
                  + (f", Laufzeit {hms(result.get('runtime', 0))} (RTF {rtf:.2f})" if rtf else ""))
            for fmt, path in written.items():
                print(f"    {fmt:<12} {path.name}")
            done.append(audio.name)
        except KeyboardInterrupt:
            print("\nAbgebrochen.")
            raise
        except Exception as exc:
            print(f"\n  ! Fehlgeschlagen: {exc}")
            traceback.print_exc()
            failed.append((audio.name, str(exc)))

    print("\n" + "=" * 66)
    print(f"  Fertig: {len(done)} · übersprungen: {len(skipped)} · fehlgeschlagen: {len(failed)}")
    for name, why in failed:
        print(f"    ! {name}: {why}")
    print(f"  Gesamtlaufzeit: {hms(time.perf_counter() - _SCRIPT_START)}")
    print("=" * 66)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    mp.freeze_support()
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    run()
