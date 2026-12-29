"""Silero VAD wrapper — shared across pipelines for consistent voice-activity detection.

Loaded via `torch.hub.load` (cached locally after first call), so it works in any
conda env that has torch ≥ 1.9 without an extra pip dependency.

Usage:
    from pipeline.vad import speech_timestamps
    regions = speech_timestamps("path/to/audio.wav")
    # → [{"start": 0.42, "end": 3.18}, {"start": 4.20, "end": 7.55}, ...]
"""
from __future__ import annotations

import os
from typing import Any, List, Optional

# Cache the loaded model + utils so we don't reload per call.
_MODEL: Optional[Any] = None
_UTILS: Optional[Any] = None
_SAMPLING_RATE = 16000


def _load_vad() -> tuple[Any, Any]:
    global _MODEL, _UTILS
    if _MODEL is not None and _UTILS is not None:
        return _MODEL, _UTILS

    import torch
    # trust_repo=True avoids the interactive y/N prompt the first time.
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
        verbose=False,
    )
    _MODEL, _UTILS = model, utils
    return model, utils


def _read_audio(audio_path: str) -> Any:
    """Read audio as a 16k mono float32 tensor. Uses ffmpeg if torchaudio can't load."""
    import torch
    try:
        import torchaudio
        wav, sr = torchaudio.load(audio_path)
        if wav.ndim > 1 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != _SAMPLING_RATE:
            wav = torchaudio.functional.resample(wav, sr, _SAMPLING_RATE)
        return wav.squeeze(0)
    except Exception:
        # ffmpeg fallback: decode to s16le pcm and convert
        import subprocess
        import numpy as np
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", audio_path,
             "-ac", "1", "-ar", str(_SAMPLING_RATE), "-f", "s16le", "-"],
            check=True, capture_output=True,
        )
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return torch.from_numpy(pcm)


def speech_timestamps(
    audio_path: str,
    *,
    min_speech_ms: int = 250,
    min_silence_ms: int = 500,
    threshold: float = 0.5,
) -> List[dict]:
    """Return a list of {"start": s, "end": s} dicts (seconds) for voiced regions.

    Parameters are aligned with FasterWhisper's defaults so that pipelines that
    use this wrapper produce comparable speech coverage to FasterWhisper's
    built-in Silero VAD.
    """
    model, utils = _load_vad()
    get_speech_timestamps = utils[0]  # documented public util
    audio = _read_audio(audio_path)

    raw = get_speech_timestamps(
        audio,
        model,
        sampling_rate=_SAMPLING_RATE,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        threshold=threshold,
    )
    return [
        {"start": float(t["start"]) / _SAMPLING_RATE, "end": float(t["end"]) / _SAMPLING_RATE}
        for t in raw
    ]


def trim_silence_to_wav(
    audio_path: str,
    out_path: str,
    *,
    pad_ms: int = 100,
) -> List[dict]:
    """Concatenate voiced regions into a new 16k mono wav file at `out_path`.

    Returns the list of speech regions on the ORIGINAL timeline (so callers can
    map ASR timestamps back). Each region carries an additional "offset" field
    pointing to its position in the trimmed output, so post-ASR remapping is:

        out_t -> regions[i].start + (out_t - regions[i].offset)
    """
    import subprocess
    regions = speech_timestamps(audio_path)
    if not regions:
        # Fall back to copying the whole file — never produce an empty wav.
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
             "-i", audio_path, "-ac", "1", "-ar", str(_SAMPLING_RATE),
             "-acodec", "pcm_s16le", "-y", out_path],
            check=True,
        )
        return [{"start": 0.0, "end": float("inf"), "offset": 0.0}]

    pad = pad_ms / 1000.0
    select = "+".join(
        f"between(t,{max(0.0, r['start'] - pad):.3f},{r['end'] + pad:.3f})"
        for r in regions
    )
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
         "-i", audio_path,
         "-af", f"aselect='{select}',asetpts=N/SR/TB",
         "-ac", "1", "-ar", str(_SAMPLING_RATE), "-acodec", "pcm_s16le",
         "-y", out_path],
        check=True,
    )

    # Annotate each region with its offset on the *trimmed* timeline.
    out: list[dict] = []
    cursor = 0.0
    for r in regions:
        dur = (r["end"] + pad) - max(0.0, r["start"] - pad)
        out.append({"start": r["start"], "end": r["end"], "offset": cursor})
        cursor += dur
    return out


def remap_timestamp(t_trimmed: float, regions: List[dict]) -> float:
    """Map a timestamp on the trimmed timeline back to the original timeline."""
    if not regions:
        return t_trimmed
    # Find the region whose offset window contains t_trimmed
    for i, r in enumerate(regions):
        next_offset = regions[i + 1]["offset"] if i + 1 < len(regions) else float("inf")
        if r["offset"] <= t_trimmed < next_offset:
            return r["start"] + (t_trimmed - r["offset"])
    # Past the end → return last region's end
    return float(regions[-1]["end"])
