import gc
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import torch

from pipeline.audio import extract_chunk, get_duration, to_wav
from pipeline.diarizer import get_cached_pipeline, load_pipeline, release_pipeline
from pipeline.model import DEFAULT_LANGUAGE, DEFAULT_MODEL, DEFAULT_NUM_SPEAKERS, get_cached_model, get_model
from pipeline.speaker import assign_speakers, group_into_segments
from pipeline.text import clean_text, build_from_words
from pipeline.types import Segment, TranscriptionResult

CHUNK_DURATION_S = 300


def preload_models(
    model_name: str = DEFAULT_MODEL,
    use_diarization: bool = True,
    device: Optional[str] = None,
) -> None:
    """Load and cache ASR model and (optionally) diarization pipeline at startup."""
    get_model(model_name)
    if use_diarization:
        load_pipeline(device)


def transcribe_words(model: Any, wav_path: str) -> List[Dict[str, Any]]:
    """Transcribe a single WAV file and return word-level timestamps."""
    words: List[Dict[str, Any]] = []
    chunk_result = model.recognize(wav_path)
    if not chunk_result or not chunk_result.text:
        return words

    punctuation_marks = {".", ",", "!", "?", ":", ";"}

    for index, (token, timestamp) in enumerate(zip(chunk_result.tokens, chunk_result.timestamps)):
        cleaned_token = clean_text(token)
        if not cleaned_token:
            continue

        if cleaned_token in punctuation_marks and words:
            words[-1]["word"] += cleaned_token
            words[-1]["raw_token"] += token
            continue

        next_ts = (
            chunk_result.timestamps[index + 1]
            if index < len(chunk_result.timestamps) - 1
            else timestamp + 0.3
        )
        words.append({
            "start": float(timestamp),
            "end": float(next_ts),
            "word": cleaned_token,
            "raw_token": token,
        })

    return words


def _build_single_speaker_segment(words: List[Dict[str, Any]]) -> List[Segment]:
    return [{
        "id": 0,
        "start": words[0]["start"] if words else 0.0,
        "end": words[-1]["end"] if words else 0.0,
        "text": clean_text(build_from_words(words)),
        "speaker": "SPEAKER_00",
    }]


def _transcribe_chunks(
    model: Any, wav_path: str, audio_duration: float, temp_dir: Path
) -> tuple[List[Dict[str, Any]], float, float]:
    words: List[Dict[str, Any]] = []
    transcription_time = 0.0
    extraction_time = 0.0
    offset = 0.0
    chunk_index = 0

    while offset < audio_duration:
        chunk_duration = min(CHUNK_DURATION_S, audio_duration - offset)
        if chunk_duration <= 0.0:
            break

        chunk_path = temp_dir / f"chunk_{chunk_index:05d}.wav"
        t0 = time.perf_counter()
        extract_chunk(wav_path, chunk_path.as_posix(), offset, chunk_duration)
        extraction_time += time.perf_counter() - t0

        t1 = time.perf_counter()
        chunk_words = transcribe_words(model, chunk_path.as_posix())
        transcription_time += time.perf_counter() - t1

        for word in chunk_words:
            word["start"] = float(word["start"]) + offset
            word["end"] = float(word["end"]) + offset
        words.extend(chunk_words)

        offset += chunk_duration
        chunk_index += 1

    return words, transcription_time, extraction_time


def transcribe_audio(
    audio_path: str,
    model_size: str = DEFAULT_MODEL,
    language: str = DEFAULT_LANGUAGE,
    num_speakers: Optional[int] = DEFAULT_NUM_SPEAKERS,
    use_diarization: bool = True,
) -> TranscriptionResult:
    source_path = Path(audio_path).expanduser().resolve()
    total_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        wav_path = (tmp_path / "input.wav").as_posix()

        preprocess_start = time.perf_counter()
        to_wav(source_path.as_posix(), wav_path)
        audio_duration = get_duration(wav_path)
        preprocessing_time = time.perf_counter() - preprocess_start

        diarization_time = 0.0
        handoff_time = 0.0
        model_load_time = 0.0
        chunk_extraction_time = 0.0
        transcription_time = 0.0
        diarization_result: Any = None

        if use_diarization:
            pipeline = get_cached_pipeline()
            diar_kwargs: Dict[str, Any] = {}
            if num_speakers is not None:
                diar_kwargs["num_speakers"] = num_speakers

            print("Diarizing...")
            t = time.perf_counter()
            diarization_result = pipeline(wav_path, **diar_kwargs)
            diarization_time = time.perf_counter() - t

            release_pipeline(pipeline)
            del pipeline
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        t = time.perf_counter()
        model = get_cached_model(model_size)
        model_load_time = time.perf_counter() - t

        print("Transcribing...")
        words, transcription_time, chunk_extraction_time = _transcribe_chunks(
            model, wav_path, audio_duration, tmp_path
        )

        if use_diarization and diarization_result is not None and words:
            t = time.perf_counter()
            words = assign_speakers(words, diarization_result)
            segments = group_into_segments(words)
            handoff_time = time.perf_counter() - t
        else:
            segments = _build_single_speaker_segment(words) if words else []

    total_time = time.perf_counter() - total_start
    full_text = clean_text(" ".join(s.get("text", "") for s in segments))

    def rtf(step: float) -> float:
        return step / audio_duration if audio_duration > 0 else 0.0

    return {
        "task": "transcribe",
        "language": language,
        "duration": audio_duration,
        "model": model_size,
        "text": full_text,
        "segments": cast(List[Segment], segments),
        "words": words,
        "audio_duration": audio_duration,
        "preprocessing_time": preprocessing_time,
        "model_load_time": model_load_time,
        "chunk_extraction_time": chunk_extraction_time,
        "transcription_time": transcription_time,
        "diarization_time": diarization_time,
        "handoff_time": handoff_time,
        "total_time": total_time,
        "transcription_rtf": rtf(transcription_time),
        "diarization_rtf": rtf(diarization_time),
        "total_rtf": rtf(total_time),
        "runtime": total_time,
    }
