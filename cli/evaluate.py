import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re
import sys
from collections import defaultdict
from itertools import permutations as _permutations
from typing import Any, cast

from jiwer import cer, wer

from pipeline.text import normalize_text
from pipeline.types import GroundTruthTurn, TranscriptionResult

_TXT_LINE = re.compile(
    r"^\[(?P<start>[0-9.]+)s\s+--?\s+(?P<end>[0-9.]+)s\]\s+(?P<speaker>[^:\]]+):\s+(?P<text>.*)$"
)
_RTTM_LINE = re.compile(
    r"^SPEAKER\s+.+?\s+\d+\s+(?P<start>[0-9.]+)\s+(?P<duration>[0-9.]+)\s+<NA>\s+<NA>\s+(?P<speaker>\S+)"
)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    if not ref:
        return 0.0
    return wer(ref, normalize_text(hypothesis))


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    if not ref:
        return 0.0
    return cer(ref, normalize_text(hypothesis))


def _get_ground_truth_path(audio_file: str) -> Path:
    audio_path = Path(audio_file).expanduser().resolve()
    for parent in [audio_path.parent, *audio_path.parents]:
        candidate = parent / "groundtruth" / f"{audio_path.stem}.rttm"
        if candidate.exists():
            return candidate
    return audio_path.parent / "groundtruth" / f"{audio_path.stem}.rttm"


def _get_ground_truth_txt_path(audio_file: str) -> Path:
    audio_path = Path(audio_file).expanduser().resolve()
    for parent in [audio_path.parent, *audio_path.parents]:
        candidate = parent / "groundtruth" / f"{audio_path.stem}.txt"
        if candidate.exists():
            return candidate
    return audio_path.parent / "groundtruth" / f"{audio_path.stem}.txt"


def _parse_rttm_file(rttm_path: Path) -> dict[str, Any]:
    if not rttm_path.exists():
        return {"turns": [], "path": str(rttm_path)}
    turns: list[GroundTruthTurn] = []
    skipped = 0
    for line in rttm_path.read_text(encoding="utf-8").splitlines():
        m = _RTTM_LINE.match(line.strip())
        if not m:
            if line.strip().startswith("SPEAKER"):
                skipped += 1
            continue
        start = float(m.group("start"))
        duration = float(m.group("duration"))
        turns.append({"start": start, "end": start + duration, "speaker": m.group("speaker").strip(), "text": ""})
    if skipped and not turns:
        print(f"WARNING: {rttm_path.name}: {skipped} SPEAKER lines not readable, "
              f"the reference is empty -- DER/WDER would be meaningless.", file=sys.stderr)
    return {"turns": turns, "path": str(rttm_path)}


def _parse_txt_file(txt_path: Path) -> dict[str, Any]:
    if not txt_path.exists():
        return {"text": "", "turns": [], "path": str(txt_path)}
    turns: list[GroundTruthTurn] = []
    full_text_parts: list[str] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = _TXT_LINE.match(line)
        if not m:
            full_text_parts.append(line)
            continue
        turns.append({
            "start": float(m.group("start")),
            "end": float(m.group("end")),
            "speaker": m.group("speaker").strip(),
            "text": m.group("text").strip(),
        })
        full_text_parts.append(m.group("text").strip())
    return {"text": " ".join(full_text_parts).strip(), "turns": turns, "path": str(txt_path)}


def _parse_ground_truth_file(ground_truth_path: Path) -> dict[str, Any]:
    if not ground_truth_path.exists():
        return {"text": "", "turns": [], "path": str(ground_truth_path)}
    turns: list[GroundTruthTurn] = []
    for line in ground_truth_path.read_text(encoding="utf-8").splitlines():
        m = _TXT_LINE.match(line.strip())
        if not m:
            continue
        turns.append({
            "start": float(m.group("start")),
            "end": float(m.group("end")),
            "speaker": m.group("speaker").strip(),
            "text": m.group("text").strip(),
        })
    return {
        "text": " ".join(t["text"] for t in turns).strip(),
        "turns": turns,
        "path": str(ground_truth_path),
    }


def load_ground_truth(audio_file: str) -> dict[str, Any]:
    txt_data = _parse_txt_file(_get_ground_truth_txt_path(audio_file))
    rttm_data = _parse_rttm_file(_get_ground_truth_path(audio_file))
    return {
        "text": txt_data["text"],
        "turns": rttm_data["turns"],
        "txt_path": txt_data["path"],
        "rttm_path": rttm_data["path"],
    }


def _speaker_at_time(turns: list[GroundTruthTurn], timestamp: float) -> str:
    for turn in turns:
        if turn["start"] <= timestamp <= turn["end"]:
            return turn["speaker"]
    return "unknown"


def _optimal_speaker_mapping(
    reference_turns: list[GroundTruthTurn],
    hypothesis_segments: list[dict[str, Any]],
) -> dict[str, str]:
    """Find the permutation of hypothesis speaker labels that best matches
    the reference labels by maximising co-occurrence time (optimal assignment).
    Returns a dict mapping hyp_speaker → ref_speaker."""
    # Build co-occurrence matrix: how much time does each (ref, hyp) pair share
    agreement: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    boundaries: set[float] = set()
    for t in reference_turns:
        boundaries.update([t["start"], t["end"]])
    for seg in hypothesis_segments:
        boundaries.update([float(seg.get("start", 0.0)), float(seg.get("end", 0.0))])

    for left, right in zip(sorted(boundaries), sorted(boundaries)[1:]):
        if right <= left:
            continue
        mid = (left + right) / 2.0
        ref_spk = _speaker_at_time(reference_turns, mid)
        if ref_spk == "unknown":
            continue
        hyp_spk = next(
            (str(s.get("speaker", "")) for s in hypothesis_segments
             if float(s.get("start", 0.0)) <= mid <= float(s.get("end", 0.0))),
            None,
        )
        if hyp_spk:
            agreement[ref_spk][hyp_spk] += right - left

    ref_spks = sorted(agreement.keys())
    hyp_spks = sorted({h for v in agreement.values() for h in v})

    if not ref_spks or not hyp_spks:
        return {}

    # Try all permutations of the smaller set; maximise total agreement
    best_score = -1.0
    best_mapping: dict[str, str] = {}

    if len(hyp_spks) <= len(ref_spks):
        for perm in _permutations(ref_spks, len(hyp_spks)):
            score = sum(agreement[r][h] for h, r in zip(hyp_spks, perm))
            if score > best_score:
                best_score = score
                best_mapping = dict(zip(hyp_spks, perm))
    else:
        for perm in _permutations(hyp_spks, len(ref_spks)):
            score = sum(agreement[r][h] for r, h in zip(ref_spks, perm))
            if score > best_score:
                best_score = score
                best_mapping = dict(zip(perm, ref_spks))

    return best_mapping  # hyp_spk → ref_spk


def _reference_overlap_regions(reference_turns: list[GroundTruthTurn]) -> list[tuple[float, float]]:
    """Return merged intervals where 2+ reference speakers are simultaneously active."""
    sorted_turns = sorted(reference_turns, key=lambda t: float(t["start"]))
    raw: list[tuple[float, float]] = []
    for i, t1 in enumerate(sorted_turns):
        for t2 in sorted_turns[i + 1:]:
            if float(t2["start"]) >= float(t1["end"]):
                break
            if str(t1["speaker"]) == str(t2["speaker"]):
                continue
            ov_s = max(float(t1["start"]), float(t2["start"]))
            ov_e = min(float(t1["end"]),   float(t2["end"]))
            if ov_e > ov_s:
                raw.append((ov_s, ov_e))
    if not raw:
        return []
    raw.sort()
    merged: list[tuple[float, float]] = [raw[0]]
    for s, e in raw[1:]:
        ms, me = merged[-1]
        if s <= me:
            merged[-1] = (ms, max(me, e))
        else:
            merged.append((s, e))
    return merged


def _in_overlap(mid: float, regions: list[tuple[float, float]]) -> bool:
    for s, e in regions:
        if s <= mid <= e:
            return True
    return False


def compute_der(
    reference_turns: list[GroundTruthTurn],
    hypothesis_segments: list[dict[str, Any]],
    exclude_overlap: bool = True,
) -> float:
    """DER computed against the post-ASR segments.

    exclude_overlap=True (default): overlap regions are removed from both
    numerator and denominator — clean-speech evaluation.
    exclude_overlap=False: overlap regions are included — raw comparison value.
    """
    if not reference_turns:
        return 0.0

    overlap_regions = _reference_overlap_regions(reference_turns)

    reference_total = sum(max(0.0, t["end"] - t["start"]) for t in reference_turns)
    if exclude_overlap:
        overlap_total = sum(e - s for s, e in overlap_regions)
        reference_total -= overlap_total
    if reference_total <= 0.0:
        return 0.0

    mapping = _optimal_speaker_mapping(reference_turns, hypothesis_segments)

    boundaries: set[float] = set()
    for t in reference_turns:
        boundaries.update([t["start"], t["end"]])
    for seg in hypothesis_segments:
        boundaries.update([float(seg.get("start", 0.0)), float(seg.get("end", 0.0))])
    for s, e in overlap_regions:
        boundaries.update([s, e])

    error = 0.0
    for left, right in zip(sorted(boundaries), sorted(boundaries)[1:]):
        if right <= left:
            continue
        mid = (left + right) / 2.0
        if exclude_overlap and _in_overlap(mid, overlap_regions):
            continue
        ref_spk = _speaker_at_time(reference_turns, mid)
        if ref_spk == "unknown":
            continue
        hyp_spk = next(
            (str(s.get("speaker", "")) for s in hypothesis_segments
             if float(s.get("start", 0.0)) <= mid <= float(s.get("end", 0.0))),
            "unknown",
        )
        mapped = mapping.get(hyp_spk, hyp_spk)
        if mapped != ref_spk:
            error += right - left

    return error / reference_total


def compute_der_from_turns(
    reference_turns: list[GroundTruthTurn],
    hypothesis_turns: list[dict[str, Any]],
) -> float:
    """Pipeline-independent DER: compares ground-truth turns to raw pyannote turns.

    Because pyannote runs on the same audio regardless of ASR, this metric isolates
    diarization quality from ASR word-coverage effects.
    """
    if not reference_turns or not hypothesis_turns:
        return 0.0
    reference_total = sum(max(0.0, t["end"] - t["start"]) for t in reference_turns)
    if reference_total == 0.0:
        return 0.0

    hyp_as_segs: list[dict[str, Any]] = [
        {"start": float(t["start"]), "end": float(t["end"]), "speaker": str(t["speaker"])}
        for t in hypothesis_turns
    ]
    mapping = _optimal_speaker_mapping(reference_turns, hyp_as_segs)

    boundaries: set[float] = set()
    for t in reference_turns:
        boundaries.update([t["start"], t["end"]])
    for seg in hyp_as_segs:
        boundaries.update([seg["start"], seg["end"]])

    error = 0.0
    for left, right in zip(sorted(boundaries), sorted(boundaries)[1:]):
        if right <= left:
            continue
        mid = (left + right) / 2.0
        ref_spk = _speaker_at_time(reference_turns, mid)
        if ref_spk == "unknown":
            continue
        hyp_spk = next(
            (s["speaker"] for s in hyp_as_segs if s["start"] <= mid <= s["end"]),
            "unknown",
        )
        mapped = mapping.get(hyp_spk, hyp_spk)
        if mapped != ref_spk:
            error += right - left

    return error / reference_total


def compute_wder(
    reference_turns: list[GroundTruthTurn],
    hypothesis_segments: list[dict[str, Any]],
    exclude_overlap: bool = True,
) -> float:
    """Word-level DER.

    exclude_overlap=True (default): words in overlap regions are excluded.
    exclude_overlap=False: all words included — raw comparison value.
    """
    if not reference_turns:
        return 0.0

    overlap_regions = _reference_overlap_regions(reference_turns)
    mapping = _optimal_speaker_mapping(reference_turns, hypothesis_segments)

    total_words = 0
    wrong_words = 0
    for seg in hypothesis_segments:
        words = [w for w in str(seg.get("text", "")).strip().split() if w]
        if not words:
            continue
        start    = float(seg.get("start", 0.0))
        end      = float(seg.get("end",   0.0))
        duration = max(0.0, end - start)
        step     = duration / len(words)
        hyp_spk  = str(seg.get("speaker", "unknown"))
        mapped   = mapping.get(hyp_spk, hyp_spk)
        for i in range(len(words)):
            mid = start + (i + 0.5) * step if step > 0.0 else (start + end) / 2.0
            if exclude_overlap and _in_overlap(mid, overlap_regions):
                continue
            total_words += 1
            ref_spk = _speaker_at_time(reference_turns, mid)
            if ref_spk == "unknown" or mapped != ref_spk:
                wrong_words += 1

    return wrong_words / total_words if total_words > 0 else 0.0


def compute_per_speaker_wer(
    reference_turns: list[GroundTruthTurn],
    hypothesis_segments: list[dict[str, Any]],
) -> dict[str, float]:
    """Return {ref_speaker: WER} using the optimal hypothesis→reference mapping.

    Only reference speakers that appear in the ground-truth turns AND have a
    matched hypothesis speaker are included.
    """
    if not reference_turns or not hypothesis_segments:
        return {}

    mapping = _optimal_speaker_mapping(reference_turns, hypothesis_segments)
    # Invert: ref_speaker → hyp_speaker
    ref_to_hyp = {v: k for k, v in mapping.items()}

    # Collect GT text per reference speaker
    gt_text_by_spk: dict[str, list[str]] = defaultdict(list)
    for t in reference_turns:
        spk = str(t.get("speaker", ""))
        txt = str(t.get("text", "")).strip()
        if txt:
            gt_text_by_spk[spk].append(txt)

    # Collect hypothesis text per mapped hypothesis speaker
    hyp_text_by_hyp: dict[str, list[str]] = defaultdict(list)
    for seg in hypothesis_segments:
        spk = str(seg.get("speaker", ""))
        txt = str(seg.get("text", "")).strip()
        if txt:
            hyp_text_by_hyp[spk].append(txt)

    result: dict[str, float] = {}
    for ref_spk, gt_parts in gt_text_by_spk.items():
        hyp_spk = ref_to_hyp.get(ref_spk)
        hyp_parts = hyp_text_by_hyp.get(hyp_spk, []) if hyp_spk else []
        gt_str  = " ".join(gt_parts)
        hyp_str = " ".join(hyp_parts)
        result[ref_spk] = compute_wer(gt_str, hyp_str)

    return result


def evaluate_result(
    result: TranscriptionResult,
    ground_truth_text: str,
    reference_turns: list[GroundTruthTurn],
) -> dict[str, Any]:
    hypothesis = str(result.get("text", ""))
    segments   = cast(list[dict[str, Any]], result.get("segments", []))
    raw_turns  = cast(list[dict[str, Any]], result.get("raw_turns", []))

    metrics: dict[str, Any] = {
        "wer":             compute_wer(ground_truth_text, hypothesis),
        "cer":             compute_cer(ground_truth_text, hypothesis),
        "der":             compute_der(reference_turns, segments, exclude_overlap=True),
        "der_raw":         compute_der(reference_turns, segments, exclude_overlap=False),
        "wder":            compute_wder(reference_turns, segments, exclude_overlap=True),
        "wder_raw":        compute_wder(reference_turns, segments, exclude_overlap=False),
        "per_speaker_wer": compute_per_speaker_wer(reference_turns, segments),
    }
    # Pipeline-independent diarization metric: GT vs. raw pyannote turns.
    if raw_turns:
        metrics["der_pyannote"] = compute_der_from_turns(reference_turns, raw_turns)
    return metrics


# --- optional emotion ground truth (consulted only when an emotion backend ran) ---

_VALENCE_MAP = {"neg": "neg", "negativ": "neg", "negative": "neg",
                "neu": "neu", "neutral": "neu",
                "pos": "pos", "positiv": "pos", "positive": "pos"}
_AROUSAL_MAP = {"low": "low", "niedrig": "low", "lo": "low",
                "mid": "mid", "mittel": "mid", "med": "mid",
                "high": "high", "hoch": "high", "hi": "high"}
# thresholds to bin a model's continuous valence/arousal (0..1) into coarse GT bins
_VAL_LO, _VAL_HI = 0.45, 0.55
_ARO_LO, _ARO_HI = 0.45, 0.55


def _get_emotion_gt_path(audio_file: str) -> Path:
    audio_path = Path(audio_file).expanduser().resolve()
    for parent in [audio_path.parent, *audio_path.parents]:
        candidate = parent / "groundtruth" / f"{audio_path.stem}.emotion.tsv"
        if candidate.exists():
            return candidate
    return audio_path.parent / "groundtruth" / f"{audio_path.stem}.emotion.tsv"


def load_emotion_ground_truth(audio_file: str) -> dict[str, Any]:
    """Parse the optional per-turn emotion GT (``<stem>.emotion.tsv``).

    Tab- or multi-space-separated columns: start end speaker emotion [valence]
    [arousal] [evidence]. Comment (#) lines, the header row, and unannotated rows
    (emotion empty or '?') are skipped — a half-filled template just yields the
    rows that are done.
    """
    path = _get_emotion_gt_path(audio_file)
    turns: list[dict[str, Any]] = []
    if not path.exists():
        return {"turns": [], "path": str(path)}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in re.split(r"\t|\s{2,}", line)]
        if len(parts) < 4 or parts[0].lower() == "start":
            continue
        emotion = parts[3].strip().lower()
        if not emotion or emotion == "?":
            continue
        try:
            start, end = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        turns.append({
            "start": start, "end": end, "speaker": parts[2].strip(),
            "emotion": emotion,
            "valence": _VALENCE_MAP.get(parts[4].strip().lower()) if len(parts) > 4 else None,
            "arousal": _AROUSAL_MAP.get(parts[5].strip().lower()) if len(parts) > 5 else None,
            "evidence": parts[6].strip() if len(parts) > 6 else "",
        })
    return {"turns": turns, "path": str(path)}


def _hyp_valence_arousal(seg: dict[str, Any]):
    """Coarse (valence, arousal) bins for a hypothesis segment that carries
    dimensional info (audio-dim / fusion); (None, None) for categorical backends."""
    src = str(seg.get("emotion_source", ""))
    scores = seg.get("emotion_scores") or {}
    a = scores.get("arousal")
    aro = ("low" if a < _ARO_LO else "high" if a > _ARO_HI else "mid") if isinstance(a, (int, float)) else None
    if src == "audio-dim":
        v = scores.get("valence")
        val = ("neg" if v < _VAL_LO else "pos" if v > _VAL_HI else "neu") if isinstance(v, (int, float)) else None
        return val, aro
    if src == "fusion":
        vs = scores.get("valence_sign")
        val = ("neg" if vs < 0 else "pos" if vs > 0 else "neu") if isinstance(vs, (int, float)) else None
        return val, aro
    return None, None


def evaluate_emotions(result: TranscriptionResult, emotion_turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Emotion metrics vs. the per-turn emotion GT. Each predicted segment is
    paired with the GT turn it overlaps most. Returns {} when nothing to score."""
    # GT turns the human marked 'uncertain' carry no usable truth — drop them.
    emotion_turns = [t for t in emotion_turns if t.get("emotion") != "uncertain"]
    segments = [s for s in cast(list[dict[str, Any]], result.get("segments", [])) if s.get("emotion")]
    if not emotion_turns or not segments:
        return {}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for seg in segments:
        s, e = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        best, best_ov = None, 0.0
        for t in emotion_turns:
            ov = min(e, t["end"]) - max(s, t["start"])
            if ov > best_ov:
                best, best_ov = t, ov
        if best is not None and best_ov > 0:
            pairs.append((best, seg))
    if not pairs:
        return {}

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    correct = 0
    for gt, seg in pairs:
        ref, hyp = gt["emotion"], str(seg.get("emotion", ""))
        confusion[ref][hyp] += 1
        if hyp == ref:
            correct += 1
            tp[ref] += 1
        else:
            fp[hyp] += 1
            fn[ref] += 1
    n = len(pairs)
    f1s = []
    for c in sorted({gt["emotion"] for gt, _ in pairs}):
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    out: dict[str, Any] = {
        "emotion_n": n,
        "emotion_accuracy": correct / n,
        "emotion_macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "emotion_confusion": {k: dict(v) for k, v in confusion.items()},
    }
    val_hits = val_tot = aro_hits = aro_tot = 0
    for gt, seg in pairs:
        hv, ha = _hyp_valence_arousal(seg)
        if gt.get("valence") and hv is not None:
            val_tot += 1
            val_hits += int(hv == gt["valence"])
        if gt.get("arousal") and ha is not None:
            aro_tot += 1
            aro_hits += int(ha == gt["arousal"])
    if val_tot:
        out["emotion_valence_acc"] = val_hits / val_tot
        out["emotion_valence_n"] = val_tot
    if aro_tot:
        out["emotion_arousal_acc"] = aro_hits / aro_tot
        out["emotion_arousal_n"] = aro_tot
    return out


def _weighted_vote(votes: list[tuple[Any, float]]) -> Any:
    """Overlap-weighted majority vote. ``votes`` is [(label, weight), ...];
    None labels are ignored. Ties break deterministically on the label string.
    Returns None when there is nothing to vote on."""
    agg: dict[Any, float] = defaultdict(float)
    for label, weight in votes:
        if label is None or label == "":
            continue
        agg[label] += weight
    if not agg:
        return None
    return max(agg.items(), key=lambda kv: (kv[1], str(kv[0])))[0]


def _speaker_turns(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse consecutive same-speaker segments into speaker turns, carrying
    each turn's per-segment emotion / valence-bin / arousal-bin votes weighted by
    segment duration. One speaker turn = one emotion unit."""
    turns: list[dict[str, Any]] = []
    for seg in segments:
        spk = seg.get("speaker")
        s, e = float(seg.get("start", 0.0)), float(seg.get("end", 0.0))
        w = (e - s) if e > s else 1.0
        hv, ha = _hyp_valence_arousal(seg)
        if turns and turns[-1]["speaker"] == spk:
            cur = turns[-1]
            cur["end"] = e
        else:
            cur = {"start": s, "end": e, "speaker": spk,
                   "label_votes": [], "val_votes": [], "aro_votes": []}
            turns.append(cur)
        cur["label_votes"].append((str(seg.get("emotion", "")), w))
        cur["val_votes"].append((hv, w))
        cur["aro_votes"].append((ha, w))
    return turns


def evaluate_emotions_unified(result: TranscriptionResult,
                              emotion_turns: list[dict[str, Any]]) -> dict[str, Any]:
    """Speaker-turn-anchored emotion metrics — the *fair cross-approach* variant.

    Where :func:`evaluate_emotions` scores every predicted segment (so a model
    that splits a turn into many sentence-segments gets a large, non-comparable
    n), this first collapses the prediction onto **speaker turns** — runs of
    consecutive same-speaker segments — and takes one duration-weighted majority
    vote of their (already coarse-normalized, see ``pipeline.emotion.base``)
    labels per turn. The emotion unit is thus one-per-speaker-turn, so ASR-first
    (fine segments) and Diarize-first (turn-shaped) become comparable. ``n`` is
    the number of *detected* speaker turns matched to a GT turn: if a model
    diarizes 4 turns where the GT has 3, that surplus is a diarization artifact
    (already measured by DER/WDER) rather than an emotion error. Keys suffixed
    ``_unified``. GT turns marked 'uncertain' are dropped (no usable truth)."""
    emotion_turns = [t for t in emotion_turns if t.get("emotion") != "uncertain"]
    segments = [s for s in cast(list[dict[str, Any]], result.get("segments", [])) if s.get("emotion")]
    if not emotion_turns or not segments:
        return {}

    # One majority-voted label per detected speaker turn, matched to the GT turn
    # it overlaps most (DER-style assignment, not GT-anchored bundling).
    paired: list[tuple[dict[str, Any], str, Any, Any]] = []
    for tn in _speaker_turns(segments):
        label = _weighted_vote(tn["label_votes"])
        if label is None:
            continue
        best, best_ov = None, 0.0
        for gt in emotion_turns:
            ov = min(tn["end"], gt["end"]) - max(tn["start"], gt["start"])
            if ov > best_ov:
                best, best_ov = gt, ov
        if best is None or best_ov <= 0:
            continue  # detected turn with no GT overlap — no truth to score against
        paired.append((best, label, _weighted_vote(tn["val_votes"]), _weighted_vote(tn["aro_votes"])))

    if not paired:
        return {}

    tp: dict[str, int] = defaultdict(int)
    fp: dict[str, int] = defaultdict(int)
    fn: dict[str, int] = defaultdict(int)
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    correct = 0
    for gt, hyp, _, _ in paired:
        ref = gt["emotion"]
        confusion[ref][hyp] += 1
        if hyp == ref:
            correct += 1
            tp[ref] += 1
        else:
            fp[hyp] += 1
            fn[ref] += 1
    n = len(paired)
    f1s = []
    for c in sorted({gt["emotion"] for gt, _, _, _ in paired}):
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    out: dict[str, Any] = {
        "emotion_n_unified": n,
        "emotion_accuracy_unified": correct / n,
        "emotion_macro_f1_unified": sum(f1s) / len(f1s) if f1s else 0.0,
        "emotion_confusion_unified": {k: dict(v) for k, v in confusion.items()},
    }
    val_hits = val_tot = aro_hits = aro_tot = 0
    for gt, _, hv, ha in paired:
        if gt.get("valence") and hv is not None:
            val_tot += 1
            val_hits += int(hv == gt["valence"])
        if gt.get("arousal") and ha is not None:
            aro_tot += 1
            aro_hits += int(ha == gt["arousal"])
    if val_tot:
        out["emotion_valence_acc_unified"] = val_hits / val_tot
        out["emotion_valence_n_unified"] = val_tot
    if aro_tot:
        out["emotion_arousal_acc_unified"] = aro_hits / aro_tot
        out["emotion_arousal_n_unified"] = aro_tot
    return out
