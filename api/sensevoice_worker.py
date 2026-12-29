#!/usr/bin/env python3
"""SenseVoice-Small subprocess worker (approach 1): per-clip ASR + speech emotion.

    python sensevoice_worker.py <manifest.json> <model_id> <output.json>

manifest.json : [{"wav": path, "index": int, "offset": float?, "speaker": str?}, ...]
output.json   : {"results": [{"index", "offset", "speaker", "text", "label", "scores"}, ...],
                 "model_load_time": float, "transcription_time": float}

SenseVoice is multi-task: a single forward pass yields the transcript AND a
speech-emotion tag, encoded as rich-text markup, e.g.
    "<|de|><|HAPPY|><|Speech|><|withitn|>Mir geht es gut."
We strip the markup for the clean transcript and lift the emotion tag out as the
label. The SER head is acoustic (language-agnostic), so it is useful even where
SenseVoice's German ASR is weak — hence running per diarization-turn clip.

Lives in the isolated ``sensevoice`` conda env (funasr/modelscope). Fails soft:
on any error it writes empty results so the calling code no-ops.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import re
import time

DEFAULT_MODEL = "iic/SenseVoiceSmall"

# SenseVoice emotion markup tokens (base.normalize_label maps these to the
# coarse comparison vocabulary; EMO_UNKNOWN intentionally falls through to "other").
_EMO_TAGS = {"HAPPY", "SAD", "ANGRY", "NEUTRAL", "FEARFUL", "DISGUSTED", "SURPRISED", "EMO_UNKNOWN"}
_TAG_RE = re.compile(r"<\|([^|]*)\|>")


def _detect_device() -> str:
    env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if env == "cuda":
        return "cuda:0"
    if env in ("mps", "cpu"):
        return "cpu"  # FunASR has no MPS path — run on CPU
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _parse_rich_text(raw: str) -> tuple[str, str]:
    """Split SenseVoice rich text into (clean_text, emotion_label)."""
    tags = _TAG_RE.findall(raw or "")
    emotion = next((t for t in tags if t in _EMO_TAGS), "")
    text = _TAG_RE.sub("", raw or "").strip()
    return text, emotion


def run(manifest_json: str, model_id: str, output_json: str) -> None:
    with open(manifest_json, encoding="utf-8") as f:
        entries = json.load(f)

    results = []
    model_load_time = 0.0
    t_inf_total = 0.0
    try:
        from funasr import AutoModel

        device = _detect_device()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if token:
            os.environ.setdefault("HF_TOKEN", token)

        t = time.perf_counter()
        print(f"Loading SenseVoice {model_id} on {device}...")
        model = AutoModel(model=model_id, trust_remote_code=False, device=device, disable_update=True)
        model_load_time = time.perf_counter() - t

        for entry in entries:
            idx = entry.get("index")
            try:
                t0 = time.perf_counter()
                out = model.generate(input=entry["wav"], cache={}, language="auto", use_itn=True)
                t_inf_total += time.perf_counter() - t0
                raw = out[0]["text"] if out else ""
                text, emotion = _parse_rich_text(raw)
                results.append({
                    "index": idx,
                    "offset": float(entry.get("offset", 0.0)),
                    "speaker": entry.get("speaker", "SPEAKER_00"),
                    "text": text,
                    "label": emotion,
                    "scores": {emotion: 1.0} if emotion else {},
                })
            except Exception as exc:  # one bad clip shouldn't sink the rest
                print(f"[sensevoice_worker] clip {idx} failed: {exc}", file=sys.stderr)
                results.append({
                    "index": idx, "offset": float(entry.get("offset", 0.0)),
                    "speaker": entry.get("speaker", "SPEAKER_00"),
                    "text": "", "label": "", "scores": {},
                })
    except Exception as exc:  # fail soft (model download / import error)
        print(f"[sensevoice_worker] error: {exc}", file=sys.stderr)
        if not results:
            results = [{
                "index": e.get("index"), "offset": float(e.get("offset", 0.0)),
                "speaker": e.get("speaker", "SPEAKER_00"), "text": "", "label": "", "scores": {},
            } for e in entries]

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(
            {"results": results, "model_load_time": model_load_time,
             "transcription_time": t_inf_total},
            f, ensure_ascii=False,
        )


if __name__ == "__main__":
    manifest = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "None") else DEFAULT_MODEL
    out_path = sys.argv[3]
    run(manifest, model, out_path)
