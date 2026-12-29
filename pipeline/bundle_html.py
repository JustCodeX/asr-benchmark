"""Transcript HTML — the exact markup the API hands out, plus a print variant.

``result_to_bundle_html`` is what ``GET /job/<id>/transcript`` returns
(api/app.py) and what the editor in tool/ loads: bare ``<div class="bundle">``
blocks, styled by tool/styles.css. It lives here (instead of in app.py) so the
CLI export can produce byte-identical HTML without importing Flask.

``result_to_print_html`` wraps the *same* bundles in a self-contained document
with the editor's look baked in — that is what gets printed to PDF.
"""
import html as _html

SPEAKER_COLORS          = ["#4e9af1", "#f06a6a", "#57c785", "#f5a623", "#9b59b6", "#1abc9c", "#e67e22", "#e74c3c"]
UNCERTAIN_THRESHOLD     = 0.65   # word probability below this → uncertain word
SEG_LOGPROB_THRESHOLD   = -0.6   # avg_logprob below this (≈ prob < 0.55) → uncertain segment
BOUNDARY_CONF_THRESHOLD = 0.4    # boundary_confidence below this → uncertain boundary


def build_text_html(seg: dict, words: list[dict]) -> str:
    """Reconstruct segment text with uncertainty spans on low-confidence words."""
    seg_start  = float(seg.get("start", 0))
    seg_end    = float(seg.get("end", 0))
    seg_word_p = float(seg.get("word_probability", 1.0))  # segment-level proxy (OpenAI Whisper)

    seg_words = [
        w for w in words
        if float(w.get("start", 0)) >= seg_start - 0.05
        and float(w.get("end", 0)) <= seg_end + 0.05
        and w.get("word", "").strip()
    ]

    if not seg_words or not any("probability" in w for w in seg_words):
        # No word-level probabilities — use segment-level proxy
        text = _html.escape(seg.get("text", "").strip())
        if seg_word_p < UNCERTAIN_THRESHOLD:
            return f'<span class="uncertain">{text}</span>'
        return text

    parts = []
    for w in seg_words:
        token = _html.escape(w.get("word", "").strip())
        prob  = float(w.get("probability", seg_word_p))
        if prob < UNCERTAIN_THRESHOLD:
            parts.append(f'<span class="uncertain">{token}</span>')
        else:
            parts.append(token)
    return " ".join(parts)


# Same bins as cli/evaluate.py / cli/make_emotion_gt.py so the editor pre-fill
# matches the GT-draft convention.
_VAL_LO, _VAL_HI = 0.45, 0.55
_ARO_LO, _ARO_HI = 0.45, 0.55
_EMO_POSITIVE    = {"joy"}
_EMO_NEGATIVE    = {"anger", "sadness", "fear", "disgust"}
_EDITOR_EMOTIONS = ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise", "uncertain")


def emotion_bundle_attrs(seg: dict) -> str:
    """data-* attributes that pre-fill the editor's emotion row.

    Only emitted when an emotion backend actually ran (presence-gated on
    seg["emotion"]), so a no-emotion run produces unchanged transcript HTML.
    Valence/arousal come from the dimensional scores when available, otherwise
    valence falls back to the sign of the coarse label (fusion convention).
    """
    emo = str(seg.get("emotion") or "")
    if not emo:
        return ""
    scores = seg.get("emotion_scores") or {}
    a, v = scores.get("arousal"), scores.get("valence")

    if isinstance(v, (int, float)):
        valence = "neg" if v < _VAL_LO else "pos" if v > _VAL_HI else "neu"
    elif emo in _EMO_POSITIVE:
        valence = "pos"
    elif emo in _EMO_NEGATIVE:
        valence = "neg"
    else:
        valence = "neu" if emo == "neutral" else ""
    arousal = ("low" if a < _ARO_LO else "high" if a > _ARO_HI else "mid") if isinstance(a, (int, float)) else ""

    src, raw = str(seg.get("emotion_source", "")), str(seg.get("emotion_raw", ""))
    detail = raw or emo
    if isinstance(a, (int, float)):
        detail += f" A={a:.2f}"
    if isinstance(v, (int, float)):
        detail += f" V={v:.2f}"
    top = scores.get(raw)
    if isinstance(top, (int, float)) and not isinstance(a, (int, float)):
        detail += f" ({top:.2f})"
    hint = f"Auto ({src}): {detail}" if src else f"Auto: {detail}"

    # "other" is not in the editor vocabulary — leave the select empty, keep the hint.
    label = emo if emo in _EDITOR_EMOTIONS else ""
    return (f' data-emotion="{label}" data-valence="{valence}" data-arousal="{arousal}"'
            f' data-emotion-hint="{_html.escape(hint, quote=True)}"')


def speaker_color_map(segments: list) -> dict:
    """Speaker → colour, assigned in order of first appearance (editor convention)."""
    speakers: list[str] = []
    for seg in segments:
        sp = seg.get("speaker", "SPEAKER_00")
        if sp not in speakers:
            speakers.append(sp)
    return {sp: SPEAKER_COLORS[i % len(SPEAKER_COLORS)] for i, sp in enumerate(speakers)}


def render_bundles(result: dict) -> str:
    """The ``<div class="bundle">`` blocks — the body of every transcript view."""
    segments = result.get("segments", [])
    words    = result.get("words", [])
    color_map = speaker_color_map(segments)

    bundles = []
    for seg in segments:
        sp      = seg.get("speaker", "SPEAKER_00")
        start   = float(seg.get("start", 0))
        end     = float(seg.get("end", 0))
        color   = color_map.get(sp, "#888888")
        avg_lp  = float(seg.get("avg_logprob", 0.0))
        bc      = float(seg.get("boundary_confidence", 1.0))
        text    = build_text_html(seg, words)

        # Segment-level uncertainty marker (low avg_logprob)
        seg_attrs = ""
        if avg_lp < SEG_LOGPROB_THRESHOLD:
            seg_attrs = ' data-uncertain-segment="1"'
        seg_attrs += emotion_bundle_attrs(seg)

        # Boundary uncertainty indicator in meta line
        bc_html = ""
        if bc < BOUNDARY_CONF_THRESHOLD:
            bc_html = f' <span class="uncertain-boundary" title="Grenz-Konfidenz {bc:.0%}">⚠</span>'

        meta = f"[{start:.2f}s – {end:.2f}s] {sp}{bc_html}"
        bundles.append(
            f'  <div class="bundle" style="border-left-color:{color}"{seg_attrs}>\n'
            f'    <div class="meta">{meta}</div>\n'
            f'    <div class="text">{text}</div>\n'
            f'  </div>'
        )
    return "\n".join(bundles)


def result_to_bundle_html(result: dict, filename: str) -> str:
    """Plain transcript HTML as served by the API (editor-loadable, unstyled)."""
    return (
        f'<!doctype html>\n<html lang="de">\n'
        f'<head><meta charset="utf-8"><title>{_html.escape(filename)}</title></head>\n'
        f'<body>\n{render_bundles(result)}\n</body>\n</html>\n'
    )


# ------------------------------------------------------------------
# Print / PDF variant — same bundles, editor look baked in
# ------------------------------------------------------------------

# Mirrors the .bundle/.meta/.text rules of tool/styles.css, minus the
# interactive states (hover/focus/active) that have no meaning on paper.
PRINT_CSS = """
@page { size: A4; margin: 16mm 14mm; }
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: #0f172a;
  font-size: 10.5pt;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
header { border-bottom: 2px solid rgba(37, 99, 235, 0.25); padding-bottom: 0.7rem; margin-bottom: 1.1rem; }
h1 { font-size: 1.35rem; margin: 0 0 0.55rem; letter-spacing: -0.01em; }
.meta-grid { display: grid; grid-template-columns: max-content 1fr; gap: 0.15rem 0.9rem; font-size: 0.78rem; color: #5b6475; }
.meta-grid dt { font-weight: 650; }
.meta-grid dd { margin: 0; }
.legend { margin-top: 0.7rem; display: flex; flex-wrap: wrap; gap: 0.4rem 0.8rem; font-size: 0.78rem; color: #5b6475; }
.legend span { display: inline-flex; align-items: center; gap: 0.3rem; }
.legend i { width: 0.7rem; height: 0.7rem; border-radius: 3px; display: inline-block; }
.bundle {
  margin: 0.55rem 0;
  padding: 0.7rem 0.85rem 0.65rem;
  border-radius: 14px;
  background: #ffffff;
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-left: 5px solid #888888;
  page-break-inside: avoid;
  break-inside: avoid;
}
.meta { margin-bottom: 0.4rem; font-size: 0.76rem; color: #5b6475; font-weight: 650; }
.text {
  border-radius: 10px;
  padding: 0.45rem 0.6rem;
  background: rgba(248, 250, 252, 0.9);
  line-height: 1.6;
  white-space: pre-wrap;
}
.text .uncertain {
  color: #9f1239;
  background: rgba(244, 114, 182, 0.22);
  border-radius: 0.28rem;
  padding: 0 0.2rem;
  box-decoration-break: clone;
  -webkit-box-decoration-break: clone;
}
.bundle[data-uncertain-segment="1"] .text { background: rgba(251, 191, 36, 0.16); }
.uncertain-boundary { color: #d97706; font-size: 0.8em; margin-left: 0.25rem; }
footer { margin-top: 1.2rem; padding-top: 0.5rem; border-top: 1px solid rgba(148, 163, 184, 0.3);
         font-size: 0.7rem; color: #8b94a5; }
"""


def result_to_print_html(result: dict, title: str, meta_rows: list, footnote: str = "") -> str:
    """Self-contained styled document — the HTML that gets printed to PDF."""
    meta_html = "\n".join(
        f"      <dt>{_html.escape(str(k))}</dt><dd>{_html.escape(str(v))}</dd>"
        for k, v in meta_rows if str(v)
    )
    color_map = speaker_color_map(result.get("segments", []))
    legend = "\n".join(
        f'      <span><i style="background:{color}"></i>{_html.escape(sp)}</span>'
        for sp, color in color_map.items()
    )
    foot = f'\n<footer>{_html.escape(footnote)}</footer>' if footnote else ""
    return (
        f'<!doctype html>\n<html lang="de">\n'
        f'<head><meta charset="utf-8"><title>{_html.escape(title)}</title>\n'
        f'<style>{PRINT_CSS}</style></head>\n'
        f'<body>\n'
        f'<header>\n  <h1>{_html.escape(title)}</h1>\n'
        f'  <dl class="meta-grid">\n{meta_html}\n  </dl>\n'
        f'  <div class="legend">\n{legend}\n  </div>\n'
        f'</header>\n'
        f'{render_bundles(result)}{foot}\n'
        f'</body>\n</html>\n'
    )
