import math
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

SILENCE_THRESHOLD = "-40dB"
SILENCE_MIN_DURATION = 0.5
SILENCE_SEARCH_WINDOW = 30.0
SILENCE_DETECT_TIMEOUT = 300
MIN_SPLIT_GAP = 5.0


def get_duration(file_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        return float(result.stdout.strip())
    except Exception:
        return 0.0


def to_wav(source_path: str, target_path: str) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-threads", "0",
        "-i", source_path,
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        target_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg conversion failed: {result.stderr}")


def extract_chunk(source_path: str, target_path: str, start_s: float, duration_s: float) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-y",
        "-ss", str(start_s), "-t", str(duration_s),
        "-i", source_path,
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        target_path,
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def detect_silence(
    file_path: str,
    silence_thresh: str = SILENCE_THRESHOLD,
    silence_duration: float = SILENCE_MIN_DURATION,
    total_duration: Optional[float] = None,
) -> List[Tuple[float, float]]:
    if not Path(file_path).exists():
        return []

    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", file_path,
        "-af", f"silencedetect=noise={silence_thresh}:d={silence_duration}",
        "-f", "null", "-",
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=SILENCE_DETECT_TIMEOUT)
        silence_points: List[Tuple[float, float]] = []
        silence_start: Optional[float] = None

        for line in result.stderr.splitlines():
            if "silence_start:" in line:
                try:
                    silence_start = float(line.split("silence_start:")[1].split()[0])
                except (ValueError, IndexError):
                    silence_start = None
            elif "silence_end:" in line and silence_start is not None:
                try:
                    silence_end = float(line.split("silence_end:")[1].split()[0])
                    silence_points.append((silence_start, silence_end))
                    silence_start = None
                except (ValueError, IndexError):
                    pass

        if silence_start is not None and total_duration is not None:
            silence_points.append((silence_start, total_duration))

        return silence_points
    except subprocess.TimeoutExpired:
        return []
    except Exception:
        return []


def find_split_points(
    total_duration: float,
    target_chunk_duration: float,
    silence_points: List[Tuple[float, float]],
    search_window: float = SILENCE_SEARCH_WINDOW,
    min_gap: float = MIN_SPLIT_GAP,
) -> List[float]:
    if not silence_points or total_duration <= target_chunk_duration:
        return []

    split_points: List[float] = []
    prev = 0.0
    num_chunks = math.ceil(total_duration / target_chunk_duration)

    for i in range(1, num_chunks):
        target_time = i * target_chunk_duration
        search_start = max(0.0, target_time - search_window)
        search_end = min(total_duration, target_time + search_window)

        candidates = [
            (start, end) for start, end in silence_points
            if start <= search_end and end >= search_start
        ]

        chosen: Optional[float] = None
        if candidates:
            candidates.sort(key=lambda s: abs(((s[0] + s[1]) / 2.0) - target_time))
            for start, end in candidates:
                split_point = (start + end) / 2.0
                if split_point > prev + min_gap and split_point <= total_duration - min_gap:
                    chosen = split_point
                    break

        if chosen is None:
            candidate = max(prev + min_gap, min(target_time, total_duration - min_gap))
            chosen = candidate if candidate <= total_duration else None

        if chosen is not None:
            split_points.append(chosen)
            prev = chosen

    return split_points
