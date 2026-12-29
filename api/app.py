import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(line_buffering=True)

import os
ROOT_DIR = Path(__file__).resolve().parent.as_posix()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "true")

import json
import re
import threading
from datetime import datetime, timedelta
import uuid
import subprocess
import time

from flask import Flask, jsonify, request, Response, render_template, send_file, send_from_directory
from waitress import serve
from werkzeug.utils import secure_filename
import psutil

from pipeline.audio import get_duration
from pipeline.bundle_html import result_to_bundle_html as _result_to_bundle_html
from pipeline.model import MODEL_CONFIGS
from pipeline.speaker import group_into_segments, nudge_bridge_words
from pipeline.resources import start_resource_tracker

from pipelines import parakeet_pipeline, faster_whisper_pipeline, whisper_pipeline, stable_whisper_pipeline
from pipelines import sensevoice_pipeline
from env_config import (PARAKEET_PYTHON, FASTER_WHISPER_PYTHON, WHISPER_PYTHON, STABLE_WHISPER_PYTHON,
                        EMOTION_PYTHON, SENSEVOICE_PYTHON)
from pipeline.emotion import annotate_emotions, VALID_BACKENDS

# No login, no TLS: only reachable from this machine unless ASR_HOST says
# otherwise. The Docker images set 0.0.0.0; Compose publishes on 127.0.0.1.
HOST     = os.environ.get("ASR_HOST", "127.0.0.1")
PORT     = 5092
THREADS  = 8

# Load the nearest .env above api/ if present: locally the repo
# root, in the container /app (usually none — Compose
# passes env_file instead).
_env_path = next((d / ".env" for d in Path(__file__).resolve().parents
                  if (d / ".env").is_file()), None)
if _env_path:
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

HF_TOKEN = os.environ.get("HF_TOKEN", "")
if not HF_TOKEN:
    try:
        from huggingface_hub import get_token as _get_token
        HF_TOKEN = _get_token() or ""
    except Exception:
        pass

# Central device detection — decide once (cuda → mps → cpu) and propagate via
# TRANSCRIBE_DEVICE so every worker subprocess (which inherits os.environ) and
# the diarizer use the same device without re-detecting. See pipeline/device.py.
from pipeline.device import detect_device
DEVICE = detect_device()
os.environ["TRANSCRIBE_DEVICE"] = DEVICE
print(f"Compute device: {DEVICE}")

# Handoff defaults — mirror cli/transcribe.py's argparse defaults (onset_bias=0.05,
# smoothing on) so the API and CLI feed the pipeline identical parameters and
# therefore produce identical results. The pipelines' own defaults differ
# (onset_bias=None, smoothing=False), so these must be passed explicitly.
HANDOFF_ONSET_BIAS = 0.05
HANDOFF_SMOOTHING  = True

# ------------------------------------------------------------------
# Model registry — maps UI model ID → pipeline + model identifier
# ------------------------------------------------------------------

MODEL_REGISTRY = {
    "parakeet-int8":       {"pipeline": "parakeet",        "model_id": "parakeet-tdt-0.6b-v3"},
    "parakeet-fp16":       {"pipeline": "parakeet",        "model_id": "grikdotnet/parakeet-tdt-0.6b-fp16"},
    "parakeet-fp32":       {"pipeline": "parakeet",        "model_id": "istupakov/parakeet-tdt-0.6b-v3-onnx"},
    "faster-whisper-de":    {"pipeline": "faster_whisper",  "model_id": "TheChola/whisper-large-v3-turbo-german-faster-whisper"},
    "faster-whisper-de-v2": {"pipeline": "faster_whisper",  "model_id": "bofenghuang/whisper-large-v2-cv11-german-ct2"},
    "faster-whisper-turbo": {"pipeline": "faster_whisper",  "model_id": "deepdml/faster-whisper-large-v3-turbo-ct2"},
    "whisper-tiny":               {"pipeline": "whisper",         "model_id": "tiny"},
    "whisper-base":               {"pipeline": "whisper",         "model_id": "base"},
    "whisper-small":              {"pipeline": "whisper",         "model_id": "small"},
    "whisper-medium":             {"pipeline": "whisper",         "model_id": "medium"},
    "stable-whisper-tiny":        {"pipeline": "stable_whisper",  "model_id": "tiny"},
    "stable-whisper-base":        {"pipeline": "stable_whisper",  "model_id": "base"},
    "stable-whisper-small":       {"pipeline": "stable_whisper",  "model_id": "small"},
    "stable-whisper-medium":      {"pipeline": "stable_whisper",  "model_id": "medium"},
    # Approach 1: multi-task ASR + speech-emotion (emotion emitted per segment).
    "sensevoice-small":           {"pipeline": "sensevoice",      "model_id": "iic/SenseVoiceSmall"},
}

# Optional: restrict the registry to the backends actually installed in this
# environment. Each single-backend Docker image sets this (e.g. ENV
# ASR_BACKENDS=parakeet, or ASR_BACKENDS=whisper,stable_whisper); a full local
# checkout with all conda envs leaves it unset and keeps serving every model.
_enabled_backends = os.environ.get("ASR_BACKENDS", "").strip()
if _enabled_backends:
    _enabled = {b.strip() for b in _enabled_backends.split(",") if b.strip()}
    MODEL_REGISTRY = {k: v for k, v in MODEL_REGISTRY.items() if v["pipeline"] in _enabled}

# ------------------------------------------------------------------
# Flask setup
# ------------------------------------------------------------------

app = Flask(__name__, template_folder="templates")
UPLOAD_DIR       = str(Path(__file__).resolve().parent / "temp_uploads")
TOOL_DIR         = Path(__file__).resolve().parent.parent / "tool"
TRANSCRIPTIONS_DIR = Path(__file__).resolve().parent.parent / "Transcriptions"
TRANSCRIPTIONS_DIR.mkdir(exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.config["UPLOAD_FOLDER"]        = UPLOAD_DIR
app.config["MAX_CONTENT_LENGTH"]   = 2000 * 1024 * 1024

progress_tracker: dict = {}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _safe_filename_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "unknown"


def _save_transcription(result: dict, audio_filename: str, model_key: str) -> None:
    token = _safe_filename_token(model_key)
    stem  = Path(audio_filename).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out   = TRANSCRIPTIONS_DIR / f"{stem}_{token}_{timestamp}.txt"

    segments    = result.get("segments", [])
    audio_dur   = float(result.get("audio_duration", 0.0))
    runtime     = float(result.get("runtime", 0.0))
    rtf         = runtime / audio_dur if audio_dur > 0 else 0.0
    speakers    = sorted({str(s.get("speaker", "?")) for s in segments})
    diarized    = any(sp != "SPEAKER_00" for sp in speakers)

    lines = [
        "TRANSCRIPTION RESULTS",
        "=" * 50,
        f"File:        {audio_filename}",
        f"Model:       {model_key}",
        f"Audio:       {audio_dur:.2f}s",
        f"Runtime:     {runtime:.2f}s",
        f"RTF:         {rtf:.3f}",
        f"Diarization: {'yes' if diarized else 'no'}",
        f"Speakers:    {', '.join(speakers)}",
        "",
        "Full Text:",
        result.get("text", "").strip(),
        "",
        "Segments:",
        "-" * 40,
    ]
    for seg in segments:
        lines.append(
            f"[{seg.get('speaker','?')}] [{seg.get('start',0):.2f}s → {seg.get('end',0):.2f}s]  {seg.get('text','').strip()}"
        )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {out}")


def _format_srt_time(seconds: float) -> str:
    delta = timedelta(seconds=seconds)
    s = str(delta)
    integer_part, _, frac = s.partition(".")
    frac = frac[:3].ljust(3, "0")
    if integer_part.count(":") == 1:
        integer_part = "0:" + integer_part
    return f"{integer_part},{frac}"


def _to_srt(segments: list) -> str:
    lines = []
    for i, seg in enumerate(segments):
        text = seg.get("text", "").strip()
        if text:
            lines += [str(i+1),
                      f"{_format_srt_time(seg['start'])} --> {_format_srt_time(seg['end'])}",
                      text, ""]
    return "\n".join(lines)


def _to_vtt(segments: list) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        text = seg.get("text", "").strip()
        if text:
            lines += [f"{_format_srt_time(seg['start']).replace(',','.')} --> {_format_srt_time(seg['end']).replace(',','.')}",
                      text, ""]
    return "\n".join(lines)


# ------------------------------------------------------------------
# Background transcription worker
# ------------------------------------------------------------------

def _save_api_transcription(result: dict, original_filename: str) -> None:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
        from save_transcript import build_transcription_report, _safe_filename_token, _emotion_token
        stem      = Path(original_filename).stem
        token     = _safe_filename_token(result.get("model", "unknown"))
        diarize_first = bool(result.get("handoff_params", {}).get("diarize_first", False))
        order     = "_diarizefirst" if diarize_first else "_asrfirst"
        emotion   = _emotion_token(result)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out       = TRANSCRIPTIONS_DIR / f"{stem}_{token}{order}{emotion}_{timestamp}.txt"
        lines     = build_transcription_report(result)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Transcription saved to: {out}")
    except Exception as exc:
        print(f"Warning: could not save transcription file: {exc}")


def _run_job(job_id: str, wav_path: str, original_filename: str,
             model_key: str, language: str, diarize: bool,
             num_speakers, diarize_first: bool, temp_files: list,
             emotion: str = "none") -> None:
    cfg = MODEL_REGISTRY[model_key]

    def progress_cb(current: int, total: int) -> None:
        progress_tracker[job_id].update({
            "current_chunk":    current,
            "total_chunks":     total,
            "progress_percent": int(current / total * 100),
        })

    try:
        audio_duration = get_duration(wav_path)
        t0 = time.perf_counter()
        _res_stop, _res_stats, _res_thread = start_resource_tracker(device=DEVICE)

        if cfg["pipeline"] == "parakeet":
            result = parakeet_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize,
                HF_TOKEN, UPLOAD_DIR, progress_cb,
                python_bin=PARAKEET_PYTHON,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )
        elif cfg["pipeline"] == "faster_whisper":
            result = faster_whisper_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize,
                HF_TOKEN, UPLOAD_DIR, progress_cb,
                python_bin=FASTER_WHISPER_PYTHON,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )
        elif cfg["pipeline"] == "stable_whisper":
            result = stable_whisper_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize,
                HF_TOKEN, UPLOAD_DIR, progress_cb,
                python_bin=STABLE_WHISPER_PYTHON,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )
        elif cfg["pipeline"] == "sensevoice":
            result = sensevoice_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize,
                HF_TOKEN, UPLOAD_DIR, progress_cb,
                python_bin=SENSEVOICE_PYTHON,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )
        else:
            result = whisper_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize,
                HF_TOKEN, UPLOAD_DIR, progress_cb,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )

        # Re-group segments from words for a cleaner speaker handoff — mirrors
        # cli/transcribe.py so the API and CLI produce identical segmentation.
        # (Skipped for diarize-first / segment-from-turns, where segments come
        # straight from the diarization turns and must not be re-nudged.)
        handoff_params = result.get("handoff_params", {})
        skip_renudge = handoff_params.get("segment_from_turns", False) or handoff_params.get("diarize_first", False)
        if result.get("words") and not skip_renudge:
            nudge_bridge_words(result["words"], max_word_duration=0.45)
            result["segments"] = [dict(seg) for seg in group_into_segments(result["words"])]
            result["text"] = " ".join(seg["text"] for seg in result["segments"])

        # Optional, additive emotion step (self-contained; on failure it leaves
        # `result` untouched — see pipeline/emotion).
        if emotion and emotion != "none":
            emotion_python = SENSEVOICE_PYTHON if emotion == "sensevoice" else EMOTION_PYTHON
            annotate_emotions(result, wav_path, emotion,
                              python_bin=emotion_python, hf_token=HF_TOKEN, upload_dir=UPLOAD_DIR)

        # Stop sampling only now, so the emotion subprocess is inside the window
        # (its cost is inside `runtime` either way). Mirrors cli/transcribe.py.
        _res_stop.set()
        _res_thread.join(timeout=5.0)  # let the sampler take its final sample + compute stats
        _res = _res_stats[0]

        result["audio_duration"] = audio_duration
        result["runtime"]        = time.perf_counter() - t0
        result["model"]          = model_key
        result["language"]       = language
        result["audio_file"]     = original_filename
        result["peak_ram_mb"]    = _res.peak_ram_mb
        result["avg_ram_mb"]     = _res.avg_ram_mb
        result["peak_cpu_pct"]   = _res.peak_cpu_pct
        result["avg_cpu_pct"]    = _res.avg_cpu_pct
        result["peak_vram_mb"]   = _res.peak_vram_mb
        result["cpu_count"]      = _res.cpu_count
        result["res_window_s"]   = _res.window_s
        result["diarization_enabled"] = diarize

        # Optional ground truth evaluation — mirrors CLI's load_ground_truth()
        gt_txt_path  = progress_tracker[job_id].get("gt_txt_path")
        gt_rttm_path = progress_tracker[job_id].get("gt_rttm_path")
        print(f"GT txt:  {gt_txt_path}")
        print(f"GT rttm: {gt_rttm_path}")
        if gt_txt_path or gt_rttm_path:
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
                from evaluate import _parse_txt_file, _parse_rttm_file, evaluate_result
                from typing import cast as _cast
                txt_data  = _parse_txt_file(Path(gt_txt_path))   if gt_txt_path  else {"text": "", "turns": []}
                rttm_data = _parse_rttm_file(Path(gt_rttm_path)) if gt_rttm_path else {"turns": []}
                gt_text   = txt_data.get("text", "")
                gt_turns  = rttm_data["turns"] if rttm_data["turns"] else txt_data.get("turns", [])
                print(f"GT text preview: {gt_text[:80]!r}")
                print(f"GT turns: {len(gt_turns)}")
                metrics   = evaluate_result(result, gt_text, _cast(list, gt_turns))
                print(f"Metrics: {metrics}")
                result.update({
                    "ground_truth": gt_text,
                    "wer":  metrics["wer"],
                    "cer":  metrics["cer"],
                    "der":  metrics["der"],
                    "wder": metrics["wder"],
                })
                if "der_raw" in metrics:
                    result["der_raw"] = metrics["der_raw"]
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"Ground truth evaluation failed: {e}")

        _save_api_transcription(result, original_filename)

        progress_tracker[job_id]["status"]           = "complete"
        progress_tracker[job_id]["progress_percent"] = 100
        progress_tracker[job_id]["result"]           = result

    except Exception as exc:
        import traceback; traceback.print_exc()
        progress_tracker[job_id]["status"]  = "error"
        progress_tracker[job_id]["message"] = str(exc)
    finally:
        for f in temp_files:
            if os.path.exists(f):
                os.remove(f)


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "models": list(MODEL_REGISTRY.keys()),
    })


@app.route("/models")
def list_models():
    return jsonify(MODEL_REGISTRY)


@app.route("/progress/<job_id>")
def get_progress(job_id):
    if job_id not in progress_tracker:
        return jsonify({"status": "not_found"}), 404
    return jsonify(progress_tracker[job_id])


@app.route("/status")
def get_status():
    for jid, p in progress_tracker.items():
        if p.get("status") == "processing":
            return jsonify({"job_id": jid, **p})
    return jsonify({"status": "idle"})


@app.route("/metrics")
def get_metrics():
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    return jsonify({
        "cpu_percent":  cpu,
        "ram_percent":  mem.percent,
        "ram_used_gb":  round(mem.used  / 1024**3, 2),
        "ram_total_gb": round(mem.total / 1024**3, 2),
    })


@app.route("/transcribe", methods=["POST"])
def start_transcription():
    """Async endpoint: starts a background job and returns {job_id} immediately."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Empty file"}), 400

    model_key    = request.form.get("model", "parakeet-int8")
    language     = request.form.get("language", "de") or "de"
    diarize      = request.form.get("diarize", "true").lower() in ("true", "1", "yes")
    diarize_first = request.form.get("diarize_first", "false").lower() in ("true", "1", "yes")
    num_spk_raw  = request.form.get("num_speakers", "")
    num_speakers = int(num_spk_raw) if num_spk_raw.isdigit() else None
    emotion      = request.form.get("emotion", "none")
    if emotion not in VALID_BACKENDS:
        emotion = "none"

    if model_key not in MODEL_REGISTRY:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    unique_id        = str(uuid.uuid4())
    original_name    = secure_filename(file.filename)
    original_path    = os.path.join(UPLOAD_DIR, f"{unique_id}_{original_name}")
    wav_path         = os.path.join(UPLOAD_DIR, f"{unique_id}.wav")
    temp_files       = [original_path]   # wav kept alive for /editor hand-off

    gt_txt_path = gt_rttm_path = None
    for field, attr in [("ground_truth_txt", "gt_txt_path"), ("ground_truth_rttm", "gt_rttm_path")]:
        f = request.files.get(field)
        if f and f.filename:
            p = os.path.join(UPLOAD_DIR, f"{unique_id}_{secure_filename(f.filename)}")
            f.save(p)
            temp_files.append(p)
            if field == "ground_truth_txt":
                gt_txt_path = p
            else:
                gt_rttm_path = p

    file.save(original_path)

    conv = subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-i", original_path, "-ac", "1", "-ar", "16000", wav_path],
        capture_output=True, text=True,
    )
    if conv.returncode != 0:
        return jsonify({"error": "FFmpeg conversion failed", "details": conv.stderr}), 500

    progress_tracker[unique_id] = {
        "status": "processing", "current_chunk": 0,
        "total_chunks": 1, "progress_percent": 0, "partial_text": "",
        "wav_path":          wav_path,
        "original_filename": original_name,
        "gt_txt_path":       gt_txt_path,
        "gt_rttm_path":      gt_rttm_path,
    }

    thread = threading.Thread(
        target=_run_job,
        args=(unique_id, wav_path, original_name, model_key, language, diarize, num_speakers, diarize_first, temp_files, emotion),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": unique_id})


@app.route("/v1/audio/transcriptions", methods=["POST"])
def openai_transcribe():
    """Synchronous OpenAI-compatible endpoint."""
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "Empty file"}), 400

    model_key       = request.form.get("model", "parakeet-int8")
    response_format = request.form.get("response_format", "json")
    language        = request.form.get("language", "de") or "de"
    diarize         = request.form.get("diarize", "false").lower() in ("true","1","yes")
    diarize_first   = request.form.get("diarize_first", "false").lower() in ("true","1","yes")
    num_spk_raw     = request.form.get("num_speakers", "")
    num_speakers    = int(num_spk_raw) if num_spk_raw.isdigit() else None
    emotion         = request.form.get("emotion", "none")
    if emotion not in VALID_BACKENDS:
        emotion = "none"

    if model_key not in MODEL_REGISTRY:
        model_key = "parakeet-int8"

    cfg          = MODEL_REGISTRY[model_key]
    unique_id    = str(uuid.uuid4())
    original_name = secure_filename(file.filename)
    original_path = os.path.join(UPLOAD_DIR, f"{unique_id}_{original_name}")
    wav_path      = os.path.join(UPLOAD_DIR, f"{unique_id}.wav")
    temp_files    = [original_path, wav_path]

    try:
        file.save(original_path)
        conv = subprocess.run(
            ["ffmpeg", "-nostdin", "-y", "-i", original_path, "-ac", "1", "-ar", "16000", wav_path],
            capture_output=True, text=True,
        )
        if conv.returncode != 0:
            return jsonify({"error": "Conversion failed"}), 500

        audio_duration = get_duration(wav_path)

        if cfg["pipeline"] == "parakeet":
            result = parakeet_pipeline.transcribe(
                wav_path, cfg["model_id"], language, num_speakers, diarize, HF_TOKEN, UPLOAD_DIR,
                python_bin=PARAKEET_PYTHON,
                diarize_first=diarize_first,
                onset_bias=HANDOFF_ONSET_BIAS,
                smoothing=HANDOFF_SMOOTHING,
            )
        elif cfg["pipeline"] == "faster_whisper":
            result = faster_whisper_pipeline.transcribe(wav_path, cfg["model_id"], language, num_speakers, diarize, HF_TOKEN, UPLOAD_DIR, python_bin=FASTER_WHISPER_PYTHON, diarize_first=diarize_first, onset_bias=HANDOFF_ONSET_BIAS, smoothing=HANDOFF_SMOOTHING)
        elif cfg["pipeline"] == "stable_whisper":
            result = stable_whisper_pipeline.transcribe(wav_path, cfg["model_id"], language, num_speakers, diarize, HF_TOKEN, UPLOAD_DIR, python_bin=STABLE_WHISPER_PYTHON, diarize_first=diarize_first, onset_bias=HANDOFF_ONSET_BIAS, smoothing=HANDOFF_SMOOTHING)
        elif cfg["pipeline"] == "sensevoice":
            result = sensevoice_pipeline.transcribe(wav_path, cfg["model_id"], language, num_speakers, diarize, HF_TOKEN, UPLOAD_DIR, python_bin=SENSEVOICE_PYTHON, diarize_first=diarize_first, onset_bias=HANDOFF_ONSET_BIAS, smoothing=HANDOFF_SMOOTHING)
        else:
            result = whisper_pipeline.transcribe(wav_path, cfg["model_id"], language, num_speakers, diarize, HF_TOKEN, UPLOAD_DIR, diarize_first=diarize_first, onset_bias=HANDOFF_ONSET_BIAS, smoothing=HANDOFF_SMOOTHING)

        # Re-group from words like the CLI / the /transcribe flow do.
        handoff_params = result.get("handoff_params", {})
        skip_renudge = handoff_params.get("segment_from_turns", False) or handoff_params.get("diarize_first", False)
        if result.get("words") and not skip_renudge:
            nudge_bridge_words(result["words"], max_word_duration=0.45)
            result["segments"] = [dict(seg) for seg in group_into_segments(result["words"])]
            result["text"] = " ".join(seg["text"] for seg in result["segments"])

        # Optional, additive emotion step (self-contained; no-op on failure).
        if emotion and emotion != "none":
            emotion_python = SENSEVOICE_PYTHON if emotion == "sensevoice" else EMOTION_PYTHON
            annotate_emotions(result, wav_path, emotion,
                              python_bin=emotion_python, hf_token=HF_TOKEN, upload_dir=UPLOAD_DIR)

        segments = result.get("segments", [])
        full_text = result.get("text", "")

        if response_format == "srt":
            return Response(_to_srt(segments), mimetype="text/plain")
        elif response_format == "vtt":
            return Response(_to_vtt(segments), mimetype="text/plain")
        elif response_format == "text":
            lines = [f"[{s.get('speaker','?')}]: {s.get('text','')}" for s in segments] if diarize else [full_text]
            return Response("\n".join(lines), mimetype="text/plain")
        else:
            return jsonify({"text": full_text, "segments": segments})

    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        for f in temp_files:
            if os.path.exists(f): os.remove(f)


# ------------------------------------------------------------------
# DAS editor + job hand-off routes
# ------------------------------------------------------------------

@app.route("/editor")
def editor_redirect():
    from flask import redirect
    return redirect("/editor/")


@app.route("/editor/")
def editor():
    return send_from_directory(str(TOOL_DIR), "index.html")


@app.route("/editor/<path:filename>")
def editor_static(filename):
    return send_from_directory(str(TOOL_DIR), filename)


@app.route("/job/<job_id>/analysis")
def job_analysis(job_id):
    entry = progress_tracker.get(job_id)
    if not entry or entry.get("status") != "complete":
        return jsonify({"error": "not complete"}), 409
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
        from save_transcript import build_transcription_report, _safe_filename_token
        lines = build_transcription_report(entry["result"])
        stem  = Path(entry.get("original_filename", "transcript")).stem
        model = _safe_filename_token(entry["result"].get("model", "unknown"))
        fname = f"{stem}_{model}_analysis.txt"
        return Response(
            ("\n".join(lines) + "\n").encode("utf-8"),
            mimetype="text/plain",
            headers={
                "Content-Disposition": f'attachment; filename="{fname}"',
                "Content-Type": "text/plain; charset=utf-8",
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/job/<job_id>/transcript")
def job_transcript(job_id):
    entry = progress_tracker.get(job_id)
    if not entry:
        return jsonify({"error": "not found"}), 404
    if entry.get("status") != "complete":
        return jsonify({"error": "not complete yet"}), 409
    html = _result_to_bundle_html(entry["result"], entry.get("original_filename", "transcript"))
    return Response(html, mimetype="text/html")


@app.route("/job/<job_id>/audio")
def job_audio(job_id):
    entry = progress_tracker.get(job_id)
    if not entry:
        return jsonify({"error": "not found"}), 404
    wav = entry.get("wav_path", "")
    if not wav or not os.path.exists(wav):
        return jsonify({"error": "audio not available"}), 404
    return send_file(wav, mimetype="audio/wav")


@app.route("/protocol", methods=["POST"])
def create_protocol():
    """Generate a protocol from any transcript — not tied to a job."""
    body              = request.get_json(force=True) or {}
    segments          = body.get("segments", [])
    speaker_roles     = body.get("speaker_roles", {})
    name_replacements = body.get("name_replacements", {})
    metadata          = body.get("metadata", {})

    llm_api_key  = os.environ.get("LLM_API_KEY", "")
    llm_base_url = os.environ.get("LLM_BASE_URL", "")
    llm_model    = os.environ.get("LLM_MODEL", "mistralai/Magistral-Small-2509")

    if not llm_api_key or not llm_base_url:
        return jsonify({"error": "LLM_API_KEY / LLM_BASE_URL not configured in .env"}), 503

    try:
        from protocol_generator import generate_protocol
        protocol = generate_protocol(
            segments, speaker_roles, name_replacements, metadata,
            {"api_key": llm_api_key, "base_url": llm_base_url, "model": llm_model},
        )
        resp = jsonify({"protocol": protocol})
        resp.headers["Access-Control-Allow-Origin"] = "*"
        return resp
    except Exception as exc:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/protocol", methods=["OPTIONS"])
def protocol_options():
    resp = jsonify({})
    resp.headers["Access-Control-Allow-Origin"]  = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "POST"
    return resp


@app.route("/job/<job_id>/protocol", methods=["POST"])
def job_protocol(job_id):
    entry = progress_tracker.get(job_id)
    if not entry or entry.get("status") != "complete":
        return jsonify({"error": "job not complete"}), 409

    body            = request.get_json(force=True) or {}
    speaker_roles   = body.get("speaker_roles", {})
    name_replacements = body.get("name_replacements", {})
    metadata        = body.get("metadata", {})
    segments        = entry["result"].get("segments", [])

    llm_api_key  = os.environ.get("LLM_API_KEY", "")
    llm_base_url = os.environ.get("LLM_BASE_URL", "")
    llm_model    = os.environ.get("LLM_MODEL", "mistralai/Magistral-Small-2509")

    if not llm_api_key or not llm_base_url:
        return jsonify({"error": "LLM_API_KEY / LLM_BASE_URL not configured in .env"}), 503

    try:
        from protocol_generator import generate_protocol
        protocol = generate_protocol(
            segments, speaker_roles, name_replacements, metadata,
            {
                "api_key":  llm_api_key,
                "base_url": llm_base_url,
                "model":    llm_model,
                "metadata": {"tags": ["Transkriptionsprotokoll"]},
            },
        )
        return jsonify({"protocol": protocol})
    except Exception as exc:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(exc)}), 500


@app.route("/job/<job_id>/cleanup", methods=["POST"])
def job_cleanup(job_id):
    entry = progress_tracker.pop(job_id, {})
    wav = entry.get("wav_path", "")
    if wav and os.path.exists(wav):
        os.remove(wav)
    return jsonify({"ok": True})


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def _open_browser() -> None:
    import webbrowser, time
    time.sleep(3)
    webbrowser.open_new_tab(f"http://127.0.0.1:{PORT}")


if __name__ == "__main__":
    print(f"Starting ASR Platform on http://localhost:{PORT}")
    threading.Thread(target=_open_browser, daemon=True).start()
    serve(app, host=HOST, port=PORT, threads=THREADS)
