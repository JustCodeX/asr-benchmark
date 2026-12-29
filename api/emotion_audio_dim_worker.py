#!/usr/bin/env python3
"""Audio-emotion subprocess worker (approach 3b) — DIMENSIONAL.

    python emotion_audio_dim_worker.py <manifest.json> <model_id> <output.json>

manifest.json : [{"wav": path, "index": int}, ...]                 (one clip per segment)
output.json   : {"results": [{"index": int, "label": str, "scores": {dim: value}}, ...],
                 "model_load_time": float, "process_time": float}

Default model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim — a
wav2vec2-large-robust fine-tune on MSP-Podcast (spontaneous, in-the-wild speech)
that predicts the three continuous affect DIMENSIONS arousal / dominance /
valence in [0, 1], instead of categorical emotions. It is far more robust on
natural conversational speech than the acted emo-DB categorical model, which
systematically over-predicts anger/fear on calm dialogue.

This checkpoint uses the audeering custom ``EmotionModel`` head (mean-pooled
wav2vec2 states → RegressionHead → 3 regression outputs), which neither
``AutoModelForAudioClassification`` nor the emo-DB ``...SpeechClassification``
head matches. We therefore define the exact class and load it directly.

To stay schema-compatible with the categorical providers, every clip also gets a
*derived* coarse label from a valence/arousal circumplex quadrant — purely a
comparison convenience; the real, lossless output is the {arousal, dominance,
valence} score dict that is always preserved.

Lives in the isolated ``emotion`` conda env (transformers + soundfile). Fails
soft: on any error it writes empty results so the calling layer no-ops.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import time

DEFAULT_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

# Output order of the audeering regression head.
_DIMS = ("arousal", "dominance", "valence")

# Valence/arousal circumplex → coarse Ekman bucket (centred at 0.5). A small
# dead-zone around the centre stays neutral; the model gives no anger/fear split
# (dimensional), so high-arousal-negative collapses to "anger".
_NEUTRAL_BAND = 0.10

# Long turns are split into short windows before regression (wav2vec2 mean-pools
# internally, so a 20 s turn dilutes any momentary affect). We average the
# dimensions across windows and also keep the peak arousal — a calm-on-average
# turn can still carry a high-arousal moment. Clips up to _SINGLE_MAX_SEC are
# scored whole (one window).
_WIN_SEC = 4.0
_HOP_SEC = 4.0
_WIN_MIN_SEC = 1.0
_SINGLE_MAX_SEC = 6.0


def _windows(audio, sr):
    """Split a mono clip into ~_WIN_SEC slices (whole clip if short enough)."""
    n = len(audio)
    if n <= int(_SINGLE_MAX_SEC * sr):
        return [audio]
    win, hop, mn = int(_WIN_SEC * sr), int(_HOP_SEC * sr), int(_WIN_MIN_SEC * sr)
    out, s = [], 0
    while s < n:
        e = min(s + win, n)
        if e - s >= mn:
            out.append(audio[s:e])
        if e >= n:
            break
        s += hop
    return out or [audio]


def _detect_device() -> str:
    env = os.environ.get("TRANSCRIBE_DEVICE", "").strip().lower()
    if env in ("cuda", "mps", "cpu"):
        return env
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _derive_label(arousal: float, valence: float) -> str:
    """Map (valence, arousal) onto a coarse categorical label for comparison."""
    da = arousal - 0.5
    dv = valence - 0.5
    if abs(da) < _NEUTRAL_BAND and abs(dv) < _NEUTRAL_BAND:
        return "neutral"
    if dv >= 0:               # positive valence → joy/content (either arousal)
        return "joy"
    if da >= 0:               # negative valence, high arousal → anger/fear/frustration
        return "anger"
    return "sadness"          # negative valence, low arousal


def _load_emotion_model(model_id: str, token, config):
    """Load the audeering custom ``EmotionModel`` (mean-pool → RegressionHead → 3 dims)."""
    import torch
    import torch.nn as nn
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class RegressionHead(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
            self.dropout = nn.Dropout(getattr(cfg, "final_dropout", 0.1))
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.num_labels)

        def forward(self, features):
            x = self.dropout(features)
            x = torch.tanh(self.dense(x))
            x = self.dropout(x)
            return self.out_proj(x)

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.wav2vec2 = Wav2Vec2Model(cfg)
            self.classifier = RegressionHead(cfg)
            self.init_weights()

        def forward(self, input_values, attention_mask=None, **kwargs):
            hidden = self.wav2vec2(input_values, attention_mask=attention_mask)[0]
            pooled = hidden.mean(dim=1)
            return self.classifier(pooled)

    return EmotionModel.from_pretrained(model_id, config=config, token=token)


def run(manifest_json: str, model_id: str, output_json: str) -> None:
    with open(manifest_json, encoding="utf-8") as f:
        entries = json.load(f)

    results = []
    model_load_time = 0.0
    t_proc = time.perf_counter()
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from transformers import AutoConfig, AutoFeatureExtractor

        device = _detect_device()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

        t = time.perf_counter()
        print(f"Loading dimensional audio-emotion model {model_id} on {device}...")
        config = AutoConfig.from_pretrained(model_id, token=token)
        extractor = AutoFeatureExtractor.from_pretrained(model_id, token=token)
        model = _load_emotion_model(model_id, token, config).to(device).eval()
        model_load_time = time.perf_counter() - t

        sr = int(getattr(extractor, "sampling_rate", 16000) or 16000)

        for entry in entries:
            idx = entry.get("index")
            try:
                audio, file_sr = sf.read(entry["wav"], dtype="float32", always_2d=False)
                if audio.ndim > 1:           # stereo safety net → mono
                    audio = audio.mean(axis=1)
                if file_sr != sr:            # clips should already be 16 kHz; resample if not
                    n = int(round(len(audio) * sr / file_sr))
                    audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                                      np.arange(len(audio)), audio).astype("float32")
                wins = _windows(audio, sr)
                rows = []
                for win in wins:
                    inputs = extractor(win, sampling_rate=sr, return_tensors="pt").to(device)
                    with torch.no_grad():
                        logits = model(**inputs)[0]
                    rows.append([float(x) for x in logits.tolist()])
                means = [sum(col) / len(col) for col in zip(*rows)]   # mean per dimension
                scores = {d: means[i] for i, d in enumerate(_DIMS) if i < len(means)}
                if len(wins) > 1 and rows and rows[0]:
                    scores["arousal_max"] = max(r[0] for r in rows)  # peak arousal across windows
                label = _derive_label(scores.get("arousal", 0.5), scores.get("valence", 0.5))
                results.append({"index": idx, "label": label, "scores": scores})
            except Exception as exc:  # one bad clip shouldn't sink the rest
                print(f"[emotion_audio_dim_worker] clip {idx} failed: {exc}", file=sys.stderr)
                results.append({"index": idx, "label": "", "scores": {}})
    except Exception as exc:  # fail soft (e.g. model download / import error)
        print(f"[emotion_audio_dim_worker] error: {exc}", file=sys.stderr)
        if not results:
            results = [{"index": e.get("index"), "label": "", "scores": {}} for e in entries]

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "results": results,
                "model_load_time": model_load_time,
                "process_time": time.perf_counter() - t_proc,
            },
            f,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    manifest = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "None") else DEFAULT_MODEL
    out_path = sys.argv[3]
    run(manifest, model, out_path)
