# pyannote_worker.py
import os
import sys
import json
import gc
import warnings
from typing import List

warnings.filterwarnings("ignore", category=UserWarning)

from pyannote.audio import Pipeline
try:
    import torch
except Exception:
    torch = None


def _merge_and_normalize_turns(all_turns: List[dict]) -> List[dict]:
    if not all_turns:
        return []
    turns = sorted(all_turns, key=lambda t: t["start"])
    merged = [turns[0].copy()]
    for t in turns[1:]:
        last = merged[-1]
        gap = t["start"] - last["end"]
        if t["speaker"] == last["speaker"] and gap <= 0.5:
            last["end"] = max(last["end"], t["end"])
        else:
            merged.append(t.copy())
    for m in merged:
        m["start"] = round(float(m["start"]), 3)
        m["end"]   = round(float(m["end"]),   3)

    # Boundary confidence: how clean is the transition INTO this turn
    merged[0]["boundary_confidence"] = 1.0
    for i in range(1, len(merged)):
        gap  = merged[i]["start"] - merged[i - 1]["end"]
        # gap > 0.5s → 1.0 (clean silence), gap < 0 → 0.0 (overlap / confusion)
        conf = max(0.0, min(1.0, (gap + 0.1) / 0.6))
        merged[i]["boundary_confidence"] = round(conf, 3)

    return merged


def run_diarization(audio_path, num_speakers, output_json, hf_token):
    print("Loading pyannote diarization pipeline...")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.0", use_auth_token=hf_token)

    try:
        # Honour central device detection set at startup (transcribe.py / app.py).
        # pyannote can use cuda/mps/cpu directly, so we follow the env var as-is.
        env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
        if env in ("cuda", "mps", "cpu"):
            device = env
        elif torch is not None and torch.cuda.is_available():
            device = "cuda"
        elif torch is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        pipeline.to(device)
        print(f"Diarization running on {device}")
    except Exception:
        pass

    num_speakers = int(num_speakers) if num_speakers != "None" else None

    # Run on full audio — chunking causes inconsistent speaker labels across
    # chunk boundaries, which inflates DER dramatically on long recordings.
    # The subprocess is already isolated, so peak RAM is freed on exit.
    print("Diarizing full audio...")
    diarization = pipeline(audio_path, num_speakers=num_speakers)

    all_turns = [
        {"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "speaker": str(speaker)}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]

    # Free pipeline RAM before writing output (mirrors parakeet_pipeline behaviour)
    del diarization
    del pipeline
    gc.collect()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    # Compute overlapping-speech regions from the raw pyannote output BEFORE
    # merging, so short back-to-back turns that happen to overlap are captured.
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from pipeline.speaker import find_overlap_regions
    overlaps = find_overlap_regions(all_turns)

    merged = _merge_and_normalize_turns(all_turns)

    # "raw_turns" is the true unmerged pyannote output — callers report it as
    # raw_turns so DER(raw) matches the in-process parakeet path. "turns" stays
    # merged for backward compatibility with existing consumers.
    with open(output_json, "w") as f:
        json.dump({"turns": merged, "raw_turns": all_turns, "overlaps": overlaps}, f)


if __name__ == "__main__":
    run_diarization(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])