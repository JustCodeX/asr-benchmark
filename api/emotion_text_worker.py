#!/usr/bin/env python3
"""Text-emotion subprocess worker (approach 2).

    python emotion_text_worker.py <input.json> <model_id> <output.json>

input.json  : {"texts": ["...", "..."]}                       (one per segment)
output.json : {"results": [{"label": str, "scores": {label: prob}}, ...],
               "model_load_time": float, "process_time": float}

Default model: ChrisLalk/German-Emotions — an XLM-RoBERTa fine-tune over the 27
GoEmotions emotion labels, applied to German text. Runs CPU-friendly. Multi-label
sigmoid head: we report every label's probability and pick the arg-max as the top
label; the layer maps it onto the coarse comparison vocabulary.

Lives in the isolated ``emotion`` conda env (transformers + torch). Designed to
fail soft: on any error it writes empty results so the calling layer no-ops
instead of crashing the run.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import sys
import json
import time

DEFAULT_MODEL = "ChrisLalk/German-Emotions"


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


def run(input_json: str, model_id: str, output_json: str) -> None:
    with open(input_json, encoding="utf-8") as f:
        texts = json.load(f).get("texts", [])

    results = []
    model_load_time = 0.0
    t_proc = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = _detect_device()
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

        t = time.perf_counter()
        print(f"Loading text-emotion model {model_id} on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, token=token)
        model.to(device).eval()
        model_load_time = time.perf_counter() - t

        id2label = model.config.id2label
        # GoEmotions head is multi-label (sigmoid); single-label heads use softmax.
        multi_label = getattr(model.config, "problem_type", None) == "multi_label_classification"

        for text in texts:
            if not text.strip():
                results.append({"label": "", "scores": {}})
                continue
            enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**enc).logits[0]
            probs = torch.sigmoid(logits) if multi_label else torch.softmax(logits, dim=-1)
            scores = {id2label[i]: float(probs[i]) for i in range(len(id2label))}
            top = max(scores.items(), key=lambda kv: kv[1])[0]
            results.append({"label": top, "scores": scores})
    except Exception as exc:  # fail soft
        print(f"[emotion_text_worker] error: {exc}", file=sys.stderr)
        if not results:
            results = [{"label": "", "scores": {}} for _ in texts]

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
    in_path = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "None") else DEFAULT_MODEL
    out_path = sys.argv[3]
    run(in_path, model, out_path)
