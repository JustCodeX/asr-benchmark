#!/usr/bin/env python3
"""Audio-emotion subprocess worker (approach 3).

    python emotion_audio_worker.py <manifest.json> <model_id> <output.json>

manifest.json : [{"wav": path, "index": int}, ...]                 (one clip per segment)
output.json   : {"results": [{"index": int, "label": str, "scores": {label: prob}}, ...],
                 "model_load_time": float, "process_time": float}

Default model: padmalcom/wav2vec2-large-emotion-detection-german — a wav2vec2
audio-classification model over emo-DB style classes (anger, boredom, disgust,
fear, happiness, sadness, neutral). Audio → emotion directly, no text involved.

That checkpoint uses the custom ``Wav2Vec2ForSpeechClassification`` head (weights
under classifier.dense/out_proj), which the stock ``AutoModelForAudioClassification``
does NOT load — it would silently re-init the head and predict noise. We detect
that architecture from the config and load it with a matching custom class;
standard audio-classification checkpoints still go through AutoModel.

Lives in the isolated ``emotion`` conda env (transformers + soundfile). Audio is
read with soundfile (clips are pre-cut to 16 kHz mono WAV — no librosa needed).
Fails soft: on any error it writes empty results so the calling layer no-ops.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import json
import time

DEFAULT_MODEL = "padmalcom/wav2vec2-large-emotion-detection-german"

# Long turns are split into short windows before classification: this model is
# trained on ~2-3 s acted utterances, so feeding a 20 s segment (mean-pooled
# inside wav2vec2) is out of distribution and washes out any real signal. We
# classify each window and average the class probabilities. Clips up to
# _SINGLE_MAX_SEC are classified whole (one window).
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


def _load_speech_classification_model(model_id: str, token, config):
    """Load a custom ``Wav2Vec2ForSpeechClassification`` checkpoint.

    Mirrors the well-known head (classifier.dense → tanh → classifier.out_proj,
    mean-pooled encoder states) used by padmalcom/m3hrdadfi-style emotion models,
    so the fine-tuned head weights load instead of being re-initialised. Defined
    lazily (torch imported by the caller) to keep the module import torch-free
    for fail-soft behaviour.
    """
    import torch
    import torch.nn as nn
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Wav2Vec2ClassificationHead(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
            self.dropout = nn.Dropout(getattr(cfg, "final_dropout", 0.1))
            self.out_proj = nn.Linear(cfg.hidden_size, cfg.num_labels)

        def forward(self, x):
            x = self.dropout(x)
            x = torch.tanh(self.dense(x))
            x = self.dropout(x)
            return self.out_proj(x)

    class Wav2Vec2ForSpeechClassification(Wav2Vec2PreTrainedModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.pooling_mode = getattr(cfg, "pooling_mode", "mean")
            self.wav2vec2 = Wav2Vec2Model(cfg)
            self.classifier = Wav2Vec2ClassificationHead(cfg)
            self.init_weights()

        def forward(self, input_values, attention_mask=None, **kwargs):
            hidden = self.wav2vec2(input_values, attention_mask=attention_mask)[0]
            if self.pooling_mode == "max":
                pooled = hidden.max(dim=1)[0]
            elif self.pooling_mode == "sum":
                pooled = hidden.sum(dim=1)
            else:
                pooled = hidden.mean(dim=1)
            return self.classifier(pooled)

    return Wav2Vec2ForSpeechClassification.from_pretrained(model_id, config=config, token=token)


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
        from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification

        device = _detect_device()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

        t = time.perf_counter()
        print(f"Loading audio-emotion model {model_id} on {device}...")
        config = AutoConfig.from_pretrained(model_id, token=token)
        extractor = AutoFeatureExtractor.from_pretrained(model_id, token=token)

        archs = config.architectures or []
        is_custom = any("SpeechClassification" in a for a in archs)
        if is_custom:
            model = _load_speech_classification_model(model_id, token, config)
            returns_tensor = True  # custom forward returns the logits tensor directly
        else:
            model = AutoModelForAudioClassification.from_pretrained(model_id, token=token)
            returns_tensor = False
        model.to(device).eval()
        model_load_time = time.perf_counter() - t

        id2label = {int(k): v for k, v in (config.id2label or {}).items()}
        sr = int(getattr(extractor, "sampling_rate", 16000) or 16000)

        for entry in entries:
            idx = entry.get("index")
            try:
                # Clips are pre-cut to 16 kHz mono WAV by the caller (pipeline.audio
                # extract_chunk), so soundfile suffices — no librosa/resampling.
                audio, file_sr = sf.read(entry["wav"], dtype="float32", always_2d=False)
                if audio.ndim > 1:           # stereo safety net → mono
                    audio = audio.mean(axis=1)
                if file_sr != sr:            # clips should already be 16 kHz; resample if not
                    n = int(round(len(audio) * sr / file_sr))
                    audio = np.interp(np.linspace(0, len(audio), n, endpoint=False),
                                      np.arange(len(audio)), audio).astype("float32")
                wins = _windows(audio, sr)
                prob_sum = None
                for win in wins:
                    inputs = extractor(win, sampling_rate=sr, return_tensors="pt").to(device)
                    with torch.no_grad():
                        out = model(**inputs)
                        logits = (out if returns_tensor else out.logits)[0]
                    p = torch.softmax(logits, dim=-1)
                    prob_sum = p if prob_sum is None else prob_sum + p
                probs = prob_sum / len(wins)   # mean class prob across windows
                scores = {id2label[i]: float(probs[i]) for i in range(len(id2label))}
                top = max(scores.items(), key=lambda kv: kv[1])[0]
                results.append({"index": idx, "label": top, "scores": scores})
            except Exception as exc:  # one bad clip shouldn't sink the rest
                print(f"[emotion_audio_worker] clip {idx} failed: {exc}", file=sys.stderr)
                results.append({"index": idx, "label": "", "scores": {}})
    except Exception as exc:  # fail soft (e.g. model download / import error)
        print(f"[emotion_audio_worker] error: {exc}", file=sys.stderr)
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
