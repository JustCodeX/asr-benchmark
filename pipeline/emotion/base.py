"""Shared contract for the modular emotion-recognition (SER) layer.

Every emotion provider annotates the segments of an existing transcription
result *in place*, adding the following keys to each segment (see
``pipeline.types.Segment``):

    emotion        : coarse, normalized label (Ekman + neutral) — for cross-model comparison
    emotion_raw    : the provider's own top label (model-specific vocabulary)
    emotion_scores : {label: probability} as returned by the provider
    emotion_source : which backend produced it ("text" / "audio" / "sensevoice")

The raw label and full score distribution are always preserved; ``emotion`` is
only a coarse bucket so that the three very different label sets (SenseVoice ~7,
German-Emotions 27, wav2vec2 7) can be compared side by side.

Providers expose ``annotate(result, wav_path, **opts) -> dict`` and may raise —
the dispatcher in ``__init__.py`` wraps them so a failing emotion step leaves
the transcript untouched (the existing pipeline never changes).
"""
from __future__ import annotations

from typing import Dict, Optional

# Coarse comparison vocabulary: Ekman's six basic emotions + neutral, plus an
# "other" catch-all for labels that don't map cleanly.
COARSE_LABELS = ("joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral", "other", "uncertain")

# Categorical backends whose top label has a real probability that a confidence
# gate can act on. The dimensional / fusion sources don't emit class
# probabilities, so the gate skips them.
_GATEABLE_SOURCES = ("text", "audio", "sensevoice")

# Maps every label any of the three providers can emit (lower-cased) onto a
# coarse bucket. Intentionally a single shared map: GoEmotions(27) /
# wav2vec2-emoDB(7) / SenseVoice all funnel through the same buckets so a
# comparison run lines up. Bucketing is a research convenience — emotion_raw
# keeps the model's original label for anyone who needs the fine granularity.
_COARSE_MAP: Dict[str, str] = {
    # --- joy / positive activation ---
    "joy": "joy", "happiness": "joy", "happy": "joy", "amusement": "joy",
    "excitement": "joy", "love": "joy", "gratitude": "joy", "optimism": "joy",
    "admiration": "joy", "approval": "joy", "caring": "joy", "pride": "joy",
    "relief": "joy", "desire": "joy",
    # --- sadness ---
    "sadness": "sadness", "sad": "sadness", "grief": "sadness",
    "disappointment": "sadness", "remorse": "sadness",
    # --- anger ---
    "anger": "anger", "angry": "anger", "annoyance": "anger", "disapproval": "anger",
    # --- fear ---
    "fear": "fear", "fearful": "fear", "nervousness": "fear", "anxiety": "fear",
    # --- disgust ---
    "disgust": "disgust", "disgusted": "disgust",
    # --- surprise / epistemic ---
    "surprise": "surprise", "surprised": "surprise", "realization": "surprise",
    "confusion": "surprise", "curiosity": "surprise",
    # --- neutral / low-arousal ---
    "neutral": "neutral", "boredom": "neutral", "embarrassment": "neutral",
}


def normalize_label(raw_label: str, source: Optional[str] = None) -> str:
    """Map a provider-specific label onto the coarse comparison vocabulary."""
    if not raw_label:
        return "other"
    key = str(raw_label).strip().lower()
    # SenseVoice wraps labels in markup, e.g. "<|HAPPY|>" — strip non-letters.
    key = key.strip("<>|").strip()
    return _COARSE_MAP.get(key, "other")


def apply_emotion(
    segment: dict,
    raw_label: str,
    scores: Dict[str, float],
    source: str,
    min_conf: float = 0.0,
) -> None:
    """Attach the emotion annotation to a single segment, in place.

    ``min_conf`` (opt-in, default 0.0 = off) gates *categorical* backends: if the
    chosen label's probability is below it, the coarse label becomes
    ``"uncertain"`` instead of a low-margin guess. The raw label and the full
    score distribution are preserved either way, so nothing is lost.
    """
    coarse = normalize_label(raw_label, source)
    scores = {str(k): float(v) for k, v in (scores or {}).items()}
    if min_conf and source in _GATEABLE_SOURCES and scores:
        conf = scores.get(str(raw_label))
        if conf is None:
            conf = max(scores.values())
        if conf < min_conf:
            coarse = "uncertain"
    segment["emotion"] = coarse
    segment["emotion_raw"] = str(raw_label)
    segment["emotion_scores"] = scores
    segment["emotion_source"] = source


def top_label(scores: Dict[str, float]) -> str:
    """Return the highest-scoring label from a score dict (or '' if empty)."""
    if not scores:
        return ""
    return max(scores.items(), key=lambda kv: kv[1])[0]
