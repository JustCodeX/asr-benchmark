import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

from pipeline.text import build_from_words, clean_text
from pipeline.types import Segment


def format_speaker_label(raw_label: str) -> str:
    m = re.search(r"(\d+)$", str(raw_label))
    return f"SPEAKER_{int(m.group(1)):02d}" if m else str(raw_label)


def _merge_turns(turns: List[Dict[str, Any]], merge_gap: float = 0.5, min_duration: float = 0.0) -> List[Dict[str, Any]]:
    """Merge adjacent same-speaker turns, then compute boundary_confidence per turn."""
    if not turns:
        return turns
    turns = sorted(turns, key=lambda t: t["start"])
    merged = [turns[0].copy()]
    for t in turns[1:]:
        last = merged[-1]
        if t["speaker"] == last["speaker"] and (t["start"] - last["end"]) <= merge_gap:
            last["end"] = max(last["end"], t["end"])
        else:
            merged.append(t.copy())
    merged = [t for t in merged if (t["end"] - t["start"]) >= min_duration]

    # Boundary confidence: how clean is the transition INTO this turn
    merged[0]["boundary_confidence"] = 1.0
    for i in range(1, len(merged)):
        gap  = float(merged[i]["start"]) - float(merged[i - 1]["end"])
        conf = max(0.0, min(1.0, (gap + 0.1) / 0.6))
        merged[i]["boundary_confidence"] = round(conf, 3)
    return merged


def diarization_to_turns(diarization: Any) -> List[Dict[str, Any]]:
    """Serialize a live pyannote Annotation into a list of turn dicts (raw, not merged)."""
    return [
        {"start": float(turn.start), "end": float(turn.end), "speaker": format_speaker_label(speaker)}
        for turn, _, speaker in diarization.itertracks(yield_label=True)
    ]


def assign_speakers(words: List[Dict[str, Any]], diarization: Any) -> List[Dict[str, Any]]:
    """Assign speaker labels using a live pyannote diarization result object."""
    turns = _merge_turns(diarization_to_turns(diarization))
    return assign_speakers_from_turns(words, turns)


def _adaptive_word_gap(words: List[Dict[str, Any]]) -> float:
    """Adaptive inter-token gap threshold (Parakeet phoneme case).

    Within a word, phoneme gaps are near zero; at a word boundary they jump.
    Use the 75th-percentile gap as the cutoff (clamped 60–200 ms) so the
    threshold sits naturally above the within-word noise floor.

    Falls back to 80 ms when there's too little data.
    """
    if len(words) < 8:
        return 0.08
    gaps = sorted(
        max(0.0, float(words[i]["start"]) - float(words[i - 1]["end"]))
        for i in range(1, len(words))
    )
    p75 = gaps[(len(gaps) * 3) // 4]
    return max(0.06, min(0.20, p75 if p75 > 0 else 0.08))


def _group_tokens_into_words(words: List[Dict[str, Any]]) -> List[List[int]]:
    """Group token indices into complete words.

    Three token styles are handled:
    - BPE/SentencePiece (▁ prefix): FasterWhisper, stable-whisper
    - Space-prefixed: some Whisper variants
    - No markers (phoneme / word-level decoder): Parakeet
      → uses an adaptive inter-token gap (≈3× median, clamped 50–150 ms)
    """
    if not words:
        return []

    # Detect whether any non-first token carries a word-start marker
    has_markers = any(
        str(w.get("raw_token", w.get("word", ""))).startswith((" ", "▁"))
        for w in words[1:]
    )

    if not has_markers:
        word_gap = _adaptive_word_gap(words)
        groups: List[List[int]] = [[0]]
        for i in range(1, len(words)):
            gap = float(words[i]["start"]) - float(words[i - 1]["end"])
            if gap > word_gap:
                groups.append([i])
            else:
                groups[-1].append(i)
        return groups

    groups: List[List[int]] = [[0]]
    for i in range(1, len(words)):
        raw = str(words[i].get("raw_token", words[i].get("word", "")))
        if raw and raw[0] in (" ", "▁"):
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


_ONSET_BIAS      = 0.05   # seconds — pyannote detects speaker changes slightly late;
                           # shift each turn's start back this far for word assignment


def _apply_onset_bias(turns: List[Dict[str, Any]], bias: Optional[float] = None) -> List[Dict[str, Any]]:
    """Return adjusted turn list that compensates for pyannote's late-detection bias.

    Each turn's start is shifted back by _ONSET_BIAS.  When turns are contiguous
    (gap < _ONSET_BIAS), the previous turn's end is truncated at the new start so
    the two turns share no overlap — the onset region is exclusively claimed by the
    incoming speaker.  When there is a large gap the previous turn's end is left
    untouched; only the start shifts.
    """
    if not turns:
        return turns
    adj = [dict(t) for t in turns]
    use_bias = _ONSET_BIAS if bias is None else float(bias)
    for i in range(1, len(adj)):
        orig_start = float(turns[i]["start"])
        adj[i]["start"] = max(0.0, orig_start - use_bias)
    return adj


def _per_token_speaker(
    word: Dict[str, Any], turns: List[Dict[str, Any]]
) -> tuple[str | None, float]:
    """Return (winning speaker, boundary_confidence) for a single token."""
    ws, we = float(word["start"]), float(word["end"])
    best_sp:  str | None = None
    best_ov:  float = 0.0
    best_bc:  float = 1.0
    for turn in turns:
        ov = max(0.0, min(we, float(turn["end"])) - max(ws, float(turn["start"])))
        if ov > best_ov:
            best_ov = ov
            best_sp = str(turn["speaker"])
            best_bc = float(turn.get("boundary_confidence", 1.0))
    return best_sp, best_bc


def choose_speaker_for_interval(
    start: float,
    end: float,
    turns: List[Dict[str, Any]],
    onset_bias: Optional[float] = None,
    frontier_window: float = 0.20,
    frontier_weight: float = 0.75,
) -> tuple[str | None, float]:
    """Pick a speaker for a time interval using total overlap plus a handoff-zone bonus.

    The frontier bonus makes the speaker active right at the start of an interval
    more competitive, which helps boundary cases where a short bridge token or
    short segment straddles a speaker change.
    """
    if not turns:
        return None, 1.0

    adjusted_turns = _apply_onset_bias(turns, bias=onset_bias)
    interval_start = float(start)
    interval_end = float(end)
    frontier_end = min(interval_end, interval_start + max(0.0, float(frontier_window)))

    speaker_score: Dict[str, float] = defaultdict(float)
    frontier_score: Dict[str, float] = defaultdict(float)
    speaker_bc: Dict[str, float] = {}

    for turn in adjusted_turns:
        turn_start = float(turn["start"])
        turn_end = float(turn["end"])
        overlap = max(0.0, min(interval_end, turn_end) - max(interval_start, turn_start))
        if overlap <= 0.0:
            continue

        sp = str(turn["speaker"])
        speaker_score[sp] += overlap
        speaker_bc.setdefault(sp, float(turn.get("boundary_confidence", 1.0)))

        frontier_overlap = max(0.0, min(frontier_end, turn_end) - max(interval_start, turn_start))
        if frontier_overlap > 0.0:
            frontier_score[sp] += frontier_overlap

    if not speaker_score:
        mid = (interval_start + interval_end) / 2.0
        closest = min(
            adjusted_turns,
            key=lambda t: min(abs(mid - float(t["start"])), abs(mid - float(t["end"]))),
        )
        return str(closest["speaker"]), float(closest.get("boundary_confidence", 1.0))

    ranked = sorted(
        speaker_score.items(),
        key=lambda kv: (kv[1] + frontier_weight * frontier_score.get(kv[0], 0.0), kv[1]),
        reverse=True,
    )
    top_sp = ranked[0][0]
    return top_sp, speaker_bc.get(top_sp, 1.0)


def nudge_bridge_words(
    words: List[Dict[str, Any]],
    max_word_duration: float = 0.35,
    max_gap: float = 0.12,
    min_followup_words: int = 2,
) -> None:
    """Move short bridge words to the incoming speaker when a handoff is obvious."""
    i = 0
    while i < len(words) - 1:
        current_sp = words[i].get("speaker")
        next_sp = words[i + 1].get("speaker")
        if current_sp == next_sp:
            i += 1
            continue

        current_len = float(words[i].get("end", 0.0)) - float(words[i].get("start", 0.0))
        gap = max(0.0, float(words[i + 1].get("start", 0.0)) - float(words[i].get("end", 0.0)))

        run_end = i + 1
        while run_end < len(words) and words[run_end].get("speaker") == next_sp:
            run_end += 1
        incoming_run_len = run_end - (i + 1)

        if current_len <= max_word_duration and gap <= max_gap and incoming_run_len >= min_followup_words:
            words[i]["speaker"] = next_sp
        i += 1


def assign_speakers_from_turns(
    words: List[Dict[str, Any]],
    turns: List[Dict[str, Any]],
    onset_bias: Optional[float] = None,
    smoothing: bool = False,
) -> List[Dict[str, Any]]:
    """Assign speaker labels using a pre-computed list of turn dicts.

    Words are always kept intact. Each compound word is assigned to whichever
    speaker owned the largest share of its duration.
    """
    if not turns:
        for word in words:
            word["speaker"]             = "SPEAKER_00"
            word["boundary_confidence"] = 1.0
        return words

    turns = _apply_onset_bias(turns, bias=onset_bias)

    for group in _group_tokens_into_words(words):
        ws = float(words[group[0]]["start"])
        we = float(words[group[-1]]["end"])
        top_sp, bc = choose_speaker_for_interval(ws, we, turns, onset_bias=onset_bias)
        for idx in group:
            words[idx]["speaker"] = top_sp or "SPEAKER_00"
            words[idx]["boundary_confidence"] = bc

    # Punctuation attaches to its preceding word's speaker
    for i in range(1, len(words)):
        if words[i].get("raw_token", "") in [".", ",", "!", "?", " .", " ,"]:
            words[i]["speaker"] = words[i - 1]["speaker"]

    # Smooth isolated single-word speaker switches (A B A → A A A)
    if smoothing:
        for i in range(1, len(words) - 1):
            if words[i - 1]["speaker"] == words[i + 1]["speaker"] and words[i]["speaker"] != words[i - 1]["speaker"]:
                words[i]["speaker"] = words[i - 1]["speaker"]

    return words


def _segment_from_words(seg_id: int, words: List[Dict[str, Any]], speaker: Optional[str]) -> Segment:
    lps = [w["avg_logprob"] for w in words if "avg_logprob" in w]
    return {
        "id":                  seg_id,
        "start":               words[0]["start"],
        "end":                 words[-1]["end"],
        "text":                clean_text(build_from_words(words)),
        "speaker":             speaker,
        "avg_logprob":         round(sum(lps) / len(lps), 4) if lps else 0.0,
        "boundary_confidence": float(words[0].get("boundary_confidence", 1.0)),
    }


def group_into_segments(words: List[Dict[str, Any]]) -> List[Segment]:
    """Group consecutive words with the same speaker into segments."""
    if not words:
        return []

    segments: List[Segment] = []
    current_words  = [words[0]]
    current_speaker: Optional[str] = words[0].get("speaker")

    for word in words[1:]:
        if word.get("speaker") != current_speaker:
            segments.append(_segment_from_words(len(segments), current_words, current_speaker))
            current_words   = [word]
            current_speaker = word.get("speaker")
        else:
            current_words.append(word)

    segments.append(_segment_from_words(len(segments), current_words, current_speaker))
    return segments

def find_overlap_regions(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return intervals where 2+ different speakers are simultaneously active."""
    sorted_turns = sorted(turns, key=lambda t: float(t["start"]))
    raw: list = []
    for i, t1 in enumerate(sorted_turns):
        for t2 in sorted_turns[i + 1:]:
            if float(t2["start"]) >= float(t1["end"]):
                break
            if str(t1.get("speaker")) == str(t2.get("speaker")):
                continue
            ov_s = max(float(t1["start"]), float(t2["start"]))
            ov_e = min(float(t1["end"]),   float(t2["end"]))
            if ov_e > ov_s:
                raw.append({
                    "start":    round(ov_s, 3),
                    "end":      round(ov_e, 3),
                    "speakers": sorted({str(t1["speaker"]), str(t2["speaker"])}),
                })
    if not raw:
        return []
    raw.sort(key=lambda o: o["start"])
    merged: list = [raw[0].copy()]
    for ov in raw[1:]:
        last = merged[-1]
        if ov["start"] <= last["end"]:
            last["end"] = max(last["end"], ov["end"])
            last["speakers"] = sorted(set(last["speakers"]) | set(ov["speakers"]))
        else:
            merged.append(ov.copy())
    return merged


def tag_overlapping(
    items: List[Dict[str, Any]],
    overlap_regions: List[Dict[str, Any]],
    min_overlap_s: float = 0.0,
) -> None:
    """Set overlapping=True on items whose time range intersects an overlap region."""
    for item in items:
        s, e = float(item.get("start", 0)), float(item.get("end", 0))
        for ov in overlap_regions:
            if max(0.0, min(e, float(ov["end"])) - max(s, float(ov["start"]))) > min_overlap_s:
                item["overlapping"] = True
                break
