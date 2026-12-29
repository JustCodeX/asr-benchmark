import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
from datetime import datetime
from typing import cast

import soundfile as sf

from pipeline.types import Segment, TranscriptionResult

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Transcriptions"


def _get_audio_duration(audio_file: str, result: TranscriptionResult) -> float:
    try:
        return float(sf.info(audio_file).duration)
    except Exception:
        segments = result.get("segments", [])
        if not segments:
            return 0.0
        return max(float(seg.get("end", 0.0)) for seg in segments)


def _safe_rtf(step_time: float, audio_duration: float) -> float:
    return step_time / audio_duration if audio_duration > 0.0 else 0.0


def _fmt_mb(value: object, floor: float = 1.0) -> str:
    """Format a megabyte reading, or 'N/A' when there is nothing to report.

    `floor` guards against reporting noise as a real measurement: an idle MPS
    context answers 0.375 MB, which used to render as a confident "0 MB" for
    every subprocess-based backend — reading as "this model used no GPU memory"
    when the truth is that a worker's VRAM is not visible from this process.
    """
    if not isinstance(value, (int, float)) or value < floor:
        return "N/A"
    return f"{value:.0f} MB"


def _fmt_pct(value: object) -> str:
    if not isinstance(value, (int, float)) or value <= 0.0:
        return "N/A"
    return f"{value:.0f}%"


def _safe_filename_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "unknown"


def _emotion_token(result: TranscriptionResult) -> str:
    """Filename suffix marking which emotion backend ran: text, audio, or none."""
    backend = result.get("emotion_backend")
    return f"_emotion{_safe_filename_token(str(backend))}" if backend else "_emotionnone"


def _bundle_segments(segments: list[Segment]) -> list[Segment]:
    """Merge consecutive same-speaker segments into one.

    Segments carrying a *different* emotion are kept separate so the emotion
    signal isn't lost in the merge (no-op when no emotion is present — then all
    segments compare equal on emotion and bundling is unchanged)."""
    if not segments:
        return segments
    bundled: list[Segment] = []
    current = cast(Segment, dict(segments[0]))
    for seg in segments[1:]:
        same_speaker = seg.get("speaker") == current.get("speaker")
        same_emotion = seg.get("emotion") == current.get("emotion")
        if same_speaker and same_emotion:
            current["text"] = f"{current.get('text', '').strip()} {seg.get('text', '').strip()}".strip()
            current["end"] = seg.get("end") or current.get("end", 0.0)
        else:
            bundled.append(current)
            current = cast(Segment, dict(seg))
    bundled.append(current)
    return bundled


def _emotion_score_detail(src: str, raw: str, scores: dict) -> str:
    """Surface the underlying numbers so the label isn't trusted blindly.

    Dimensional backend (``audio-dim``) shows the raw arousal/dominance/valence
    (the actual signal — its coarse label is only a circumplex-quadrant
    derivation and is brittle near the centre). Categorical backends show the
    confidence ``p`` of the chosen label, exposing saturated/low-margin calls.
    """
    if not scores:
        return ""
    if src == "audio-dim":
        parts = [f"{abbr}={scores[key]:.2f}"
                 for abbr, key in (("A", "arousal"), ("D", "dominance"), ("V", "valence"))
                 if isinstance(scores.get(key), (int, float))]
        amax, amean = scores.get("arousal_max"), scores.get("arousal")
        if isinstance(amax, (int, float)) and isinstance(amean, (int, float)) and amax - amean > 0.05:
            parts.append(f"(A↑{amax:.2f})")   # arousal peaked higher within the turn
        return " " + " ".join(parts) if parts else ""
    if src == "fusion":
        vs, a = scores.get("valence_sign"), scores.get("arousal")
        parts = []
        if isinstance(vs, (int, float)):
            parts.append("V=" + ("+" if vs > 0 else "−" if vs < 0 else "0"))
        if isinstance(a, (int, float)):
            parts.append(f"A={a:.2f}")
        return " " + " ".join(parts) if parts else ""
    conf = scores.get(raw)
    if not isinstance(conf, (int, float)):
        conf = max((v for v in scores.values() if isinstance(v, (int, float))), default=None)
    return f" p={conf:.2f}" if isinstance(conf, (int, float)) else ""


def _emotion_tag(seg: Segment) -> str:
    """Compact ' [Emotion: ...]' marker, or '' when the segment has no emotion."""
    emo = seg.get("emotion")
    if not emo:
        return ""
    raw = str(seg.get("emotion_raw", ""))
    src = str(seg.get("emotion_source", ""))
    detail = emo if (not raw or raw.lower() == emo) else f"{emo} ({raw})"
    detail += _emotion_score_detail(src, raw, seg.get("emotion_scores") or {})
    return f" [Emotion: {detail}; {src}]" if src else f" [Emotion: {detail}]"


def build_transcription_report(result: TranscriptionResult) -> list[str]:
    audio_file = str(result.get("audio_file", "unknown_audio"))
    model_size = str(result.get("model", "unknown_model"))

    runtime = float(result.get("runtime", 0.0))
    preprocessing_time = float(result.get("preprocessing_time", 0.0))
    model_load_time = float(result.get("model_load_time", 0.0))
    chunk_extraction_time = float(result.get("chunk_extraction_time", 0.0))
    transcription_time = float(result.get("transcription_time", 0.0))
    diarization_time = float(result.get("diarization_time", 0.0))
    handoff_time = float(result.get("handoff_time", 0.0))
    audio_duration = float(result.get("audio_duration", 0.0)) or _get_audio_duration(audio_file, result)

    segments = cast(list[Segment], result.get("segments", []))
    speakers = sorted({str(seg.get("speaker", "unknown")) for seg in segments})
    # Trust the explicit flag; the speaker-label heuristic below is only a
    # fallback for older results that predate it. It reported "yes" for every
    # --no-diarize run, because undiarized segments still carry SPEAKER_00.
    enabled = result.get("diarization_enabled")
    if isinstance(enabled, bool):
        has_diarization = enabled
    else:
        has_diarization = any(s != "unknown" for s in speakers)
    diarize_first = bool(cast(dict, result.get("handoff_params", {})).get("diarize_first", False))
    der          = float(result.get("der", 0.0))
    der_raw      = result.get("der_raw")
    wder         = float(result.get("wder", 0.0))
    peak_ram_mb  = result.get("peak_ram_mb")
    avg_ram_mb   = result.get("avg_ram_mb")
    peak_cpu_pct = result.get("peak_cpu_pct")
    avg_cpu_pct  = result.get("avg_cpu_pct")
    peak_vram_mb = result.get("peak_vram_mb")
    cpu_count    = result.get("cpu_count") or 0
    res_window_s = float(result.get("res_window_s") or 0.0)
    cpu_ceiling  = f" of {cpu_count * 100}% ({cpu_count} cores)" if cpu_count else ""

    def rtf(t: float) -> float:
        return _safe_rtf(t, audio_duration)

    tracked_total = (
        preprocessing_time + model_load_time + chunk_extraction_time
        + transcription_time + diarization_time + handoff_time
    )
    overhead = max(0.0, runtime - tracked_total)

    lines = [
        "TRANSCRIPTION RESULTS",
        "=" * 50,
        "",
        f"Audio File: {audio_file}",
        f"Model: {model_size}",
        f"Language: {result.get('language', 'unknown')}",
        "",
        f"Runtime: {runtime:.2f}s",
        f"  - Preprocessing:       {preprocessing_time:.2f}s  (RTF: {rtf(preprocessing_time):.3f})",
        f"  - Model Load:          {model_load_time:.2f}s  (RTF: {rtf(model_load_time):.3f})",
        f"  - Chunk Extraction:    {chunk_extraction_time:.2f}s  (RTF: {rtf(chunk_extraction_time):.3f})",
        f"  - Transcription:       {transcription_time:.2f}s  (RTF: {rtf(transcription_time):.3f})",
        f"  - Diarization:         {diarization_time:.2f}s  (RTF: {rtf(diarization_time):.3f})",
        f"  - Speaker Handoff:     {handoff_time:.2f}s  (RTF: {rtf(handoff_time):.3f})",
        f"  - Interpreter+Imports: {overhead:.2f}s  (Python startup, torch/pyannote import, eval, save)",
        f"Audio Duration: {audio_duration:.2f}s",
        f"Diarization: {'yes' if has_diarization else 'no'}",
        f"Diarization order: {'diarize-first (per-turn clips)' if diarize_first else 'asr-first (chunked, post-hoc handoff)'}",
        f"Speakers: {', '.join(speakers) if speakers else 'unknown'}",
        f"Total RTF: {rtf(runtime):.3f}",
        f"Peak RAM:  {_fmt_mb(peak_ram_mb)}  (Ø {_fmt_mb(avg_ram_mb)})",
        f"Peak CPU:  {_fmt_pct(peak_cpu_pct)}{cpu_ceiling}  (Ø {_fmt_pct(avg_cpu_pct)})",
        f"Peak VRAM: {_fmt_mb(peak_vram_mb)}",
        f"Sampler window: {res_window_s:.2f}s of {runtime:.2f}s runtime"
        f"  ({res_window_s / runtime * 100:.0f}% covered)" if runtime > 0 else "Sampler window: N/A",
        "",
        "Full Text:",
        result.get("text", "").strip(),
        "",
        "Detailed Segments:",
        "-" * 40,
    ]

    for seg in _bundle_segments(segments):
        lines.append(
            f"Speaker {seg.get('speaker', 'unknown')}:{_emotion_tag(seg)} "
            f"[{seg.get('start', 0.0)}s --> {seg.get('end', 0.0)}s] "
            f"{seg.get('text', '').strip()}"
        )

    lines.extend([
        "-" * 40,
        "Ground Truth:",
        str(result.get("ground_truth", "N/A")).strip(),
        f"WER:      {result.get('wer', 0.0):.3f}",
        f"CER:      {result.get('cer', 0.0):.3f}",
        f"DER:      {der:.3f}      (post-ASR segments, depends on word coverage)",
        f"DER (raw):{f' {float(der_raw):.3f}' if der_raw is not None else ' N/A'}   (same segments, overlap regions included)",
        f"WDER:     {wder:.3f}",
        f"RTF (Total):            {rtf(runtime):.3f}",
        f"RTF (Preprocessing):    {rtf(preprocessing_time):.3f}",
        f"RTF (Model Load):       {rtf(model_load_time):.3f}",
        f"RTF (Chunk Extraction): {rtf(chunk_extraction_time):.3f}",
        f"RTF (Transcription):    {rtf(transcription_time):.3f}",
        f"RTF (Diarization):      {rtf(diarization_time):.3f}",
        f"RTF (Speaker Handoff):  {rtf(handoff_time):.3f}",
        f"Peak RAM (process+children): {_fmt_mb(peak_ram_mb)}  (Ø {_fmt_mb(avg_ram_mb)})",
        f"Peak CPU (process+children): {_fmt_pct(peak_cpu_pct)}{cpu_ceiling}  (Ø {_fmt_pct(avg_cpu_pct)})",
        f"Peak VRAM (MPS/CUDA):        {_fmt_mb(peak_vram_mb)}   (live tensors only; a worker subprocess' VRAM is not visible here)",
    ])

    # Emotion summary — only when an emotion backend actually ran (presence-gated
    # so a no-emotion run produces byte-identical output).
    emotion_backend = result.get("emotion_backend")
    if emotion_backend:
        emo_time = float(result.get("emotion_time", 0.0))
        emo_load = float(result.get("emotion_model_load_time", 0.0))
        lines.extend([
            f"Emotion backend: {emotion_backend}",
            f"Emotion time:    {emo_time:.2f}s  (model load {emo_load:.2f}s)  (RTF: {rtf(emo_time):.3f})",
        ])
        # Emotion eval vs. ground truth — only when an emotion GT was scored.
        if result.get("emotion_n"):
            lines.append(
                f"Emotion eval (vs GT): accuracy {float(result.get('emotion_accuracy', 0.0)):.3f}  "
                f"macro-F1 {float(result.get('emotion_macro_f1', 0.0)):.3f}  (n={result.get('emotion_n')})"
            )
            if result.get("emotion_valence_acc") is not None:
                lines.append(f"  valence-agreement: {float(result['emotion_valence_acc']):.3f} (n={result.get('emotion_valence_n')})")
            if result.get("emotion_arousal_acc") is not None:
                lines.append(f"  arousal-agreement: {float(result['emotion_arousal_acc']):.3f} (n={result.get('emotion_arousal_n')})")
        # Speaker-turn-anchored (fair cross-approach) eval: one majority-voted
        # label per detected speaker turn, so n tracks turns (not fine segments)
        # and ASR-first / Diarize-first become comparable.
        if result.get("emotion_n_unified"):
            lines.append(
                f"Emotion eval (speaker-turn, fair): accuracy {float(result.get('emotion_accuracy_unified', 0.0)):.3f}  "
                f"macro-F1 {float(result.get('emotion_macro_f1_unified', 0.0)):.3f}  (n={result.get('emotion_n_unified')})"
            )
            if result.get("emotion_valence_acc_unified") is not None:
                lines.append(f"  valence-agreement: {float(result['emotion_valence_acc_unified']):.3f} (n={result.get('emotion_valence_n_unified')})")
            if result.get("emotion_arousal_acc_unified") is not None:
                lines.append(f"  arousal-agreement: {float(result['emotion_arousal_acc_unified']):.3f} (n={result.get('emotion_arousal_n_unified')})")

    return lines


def save_transcription_to_file(result: TranscriptionResult) -> None:
    audio_file = str(result.get("audio_file", "unknown_audio"))
    model_token = _safe_filename_token(str(result.get("model", "unknown_model")))
    diarize_first = bool(cast(dict, result.get("handoff_params", {})).get("diarize_first", False))
    order_token = "_diarizefirst" if diarize_first else "_asrfirst"
    emotion_token = _emotion_token(result)
    audio_path = Path(audio_file)

    if not audio_path.exists():
        print(f"Audio file not found: {audio_file}")
        return

    try:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = OUTPUT_DIR / f"{audio_path.stem}_{model_token}{order_token}{emotion_token}_{timestamp}.txt"
        report = build_transcription_report(result)
        output_file.write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"Transcription saved to: {output_file}")
    except Exception as exc:
        print(f"Error saving transcription: {exc}")
