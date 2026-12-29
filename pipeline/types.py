from typing import Dict, List, TypedDict, Any


class Segment(TypedDict, total=False):
    id: int
    start: float
    end: float
    text: str
    speaker: str
    # --- optional emotion annotation (modular SER layer, pipeline/emotion/) ---
    # Only present when an emotion backend was run; the base pipeline never sets these.
    emotion: str                    # coarse, normalized label (Ekman + neutral) for cross-model comparison
    emotion_raw: str                # the provider's own top label (model-specific vocabulary)
    emotion_scores: Dict[str, float]  # {label: probability} as returned by the provider
    emotion_source: str             # which backend produced it ("text" / "audio" / "sensevoice")


class TranscriptionResult(TypedDict, total=False):
    task: str
    language: str
    duration: float
    model: str
    text: str
    segments: List[Segment]
    words: List[dict]
    audio_duration: float
    preprocessing_time: float
    model_load_time: float
    chunk_extraction_time: float
    transcription_time: float
    diarization_time: float
    handoff_time: float
    total_time: float
    transcription_rtf: float
    diarization_rtf: float
    total_rtf: float
    runtime: float
    audio_file: str
    ground_truth: str
    wer: float
    cer: float
    der: float
    wder: float
    peak_ram_mb:  float
    avg_ram_mb:   float
    peak_cpu_pct: float
    avg_cpu_pct:  float
    peak_vram_mb: float
    cpu_count:    int    # logical cores; CPU% ceiling is cpu_count * 100
    res_window_s: float  # wall-clock span the resource sampler covered
    diarization_enabled: bool
    # --- optional emotion annotation (modular SER layer, pipeline/emotion/) ---
    emotion_backend: str            # which SER backend was run ("text"/"audio"/"sensevoice"), if any
    emotion_time: float             # wall-clock spent in the emotion step
    emotion_model_load_time: float  # of which, loading the emotion model


class GroundTruthTurn(TypedDict):
    start: float
    end: float
    speaker: str
    text: str
