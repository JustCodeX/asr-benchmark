import re
from typing import Any, Dict, List


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("▁", " ").strip()
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_text(text: str) -> str:
    # Normalize German umlauts before stripping so ü/ö/ä/ß survive as ASCII equivalents
    _UMLAUT = {"ü": "ue", "ö": "oe", "ä": "ae", "ß": "ss",
               "Ü": "ue", "Ö": "oe", "Ä": "ae"}
    for ch, repl in _UMLAUT.items():
        text = text.replace(ch, repl)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_from_words(words: List[Dict[str, Any]]) -> str:
    token_stream = "".join(
        str(word.get("raw_token", word.get("word", ""))) for word in words
    )
    return clean_text(token_stream)
