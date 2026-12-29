import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

from pipeline.audio import extract_chunk


def build_turn_manifest(
    source_wav: str,
    turns: List[Dict[str, object]],
    upload_dir: str,
    prefix: str,
) -> Tuple[str, List[str]]:
    """Extract one clip per diarization turn and write a worker manifest."""
    upload_path = Path(upload_dir)
    manifest_path = upload_path / f"{prefix}_manifest.json"
    manifest_entries: List[Dict[str, object]] = []
    temp_paths: List[str] = []

    for index, turn in enumerate(turns):
        start = max(0.0, float(turn.get("start", 0.0)))
        end = max(start, float(turn.get("end", 0.0)))
        duration = end - start
        if duration <= 0.0:
            continue

        clip_path = upload_path / f"{prefix}_turn_{index:03d}.wav"
        extract_chunk(source_wav, clip_path.as_posix(), start, duration)
        temp_paths.append(clip_path.as_posix())
        manifest_entries.append(
            {
                "wav": clip_path.as_posix(),
                "offset": start,
                "speaker": str(turn.get("speaker", "SPEAKER_00")),
            }
        )

    manifest_path.write_text(json.dumps(manifest_entries, ensure_ascii=False), encoding="utf-8")
    temp_paths.append(manifest_path.as_posix())
    return manifest_path.as_posix(), temp_paths


def cleanup_paths(paths: List[str]) -> None:
    for path in paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass