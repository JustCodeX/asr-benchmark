# Emotion label mapping across backends

## Backend labels → shared taxonomy

```
  TEXT                   AUDIO (emo-DB)      AUDIO-DIM            FUSION
  ChrisLalk/             padmalcom/          audeering/           text valence
  German-Emotions        wav2vec2-emoDB      wav2vec2-msp-dim     + audio-dim arousal
  (GoEmotions, 27 cl.)   (7 cl.)            (continuous)         (4 cl.)
  ─────────────────      ─────────────────   ─────────────────    ──────────────────
  joy              ─┐    happiness       ─┐  V>0.65 + A>0.55 ─┐  joy          ─┐
  happiness        ─┤    happy           ─┤                   ├─► joy           │
  amusement        ─┤                    ─┘                   │   (V-sign=+1)   │
  excitement       ─┤                                         │                 │
  love, gratitude  ─┤                                         │                 │
  optimism, pride  ─┤                                         │                 │
  admiration       ─┤                                         │                 │
  approval, caring ─┤                                         │                 │
  relief, desire   ─┘                                         │                 │
                                                              │                 │
  sadness          ─┐    sadness         ─┐  V<0.45 + A<0.55 ─┼► sadness       ├──► GT
  sad              ─┤    sad             ─┤                   │   (V-sign=-1,   │    classes
  grief            ─┤                    ─┘                   │    A low)       │    ─────────
  disappointment   ─┤                                         │                 │    joy
  remorse          ─┘                                         │                 │    sadness
                                                              │                 │    anger
  anger            ─┐    anger           ─┐  V<0.45 + A>0.55 ─┼► anger         │    fear
  angry            ─┤    angry           ─┤                   │   (V-sign=-1,   │    disgust
  annoyance        ─┤                    ─┘                   │    A high)      │    surprise
  disapproval      ─┘                                         │                 │    neutral
                                                              │                 │    other
  fear             ─┐    fear            ─┐  (no direct      ─┼► fear           │    uncertain
  fearful          ─┤    fearful         ─┤   equivalent)     │                 │
  nervousness      ─┤                    ─┘                   │                 │
  anxiety          ─┘                                         │                 │
                                                              │                 │
  disgust          ─┐    disgust         ─┐                  ─┼► disgust        │
  disgusted        ─┘                    ─┘                   │                 │
                                                              │                 │
  surprise         ─┐    (none)           │  (no direct      ─┼► surprise       │
  surprised        ─┤                     │   equivalent)     │                 │
  realization      ─┤                     │                   │                 │
  confusion        ─┤                     │                   │                 │
  curiosity        ─┘                     │                   │                 │
                                          │                   │                 │
  neutral          ─┐    neutral         ─┐  0.45≤V≤0.65 ────┼► neutral        │
  boredom          ─┤    boredom         ─┤  or A mid         │   (V-sign=0)    │
  embarrassment    ─┘                    ─┘                   │                 │
                                                              │                 │
  (no match)        ──── (no match)      ── (outside)    ─────┴► other     ─────┘
                                                                  uncertain (GT-only,
                                                                  no scoring)
```

---

## Scoring flow per segment

```
  Raw label              normalize_label()           seg["emotion"]
  "happiness"      ─────────────────────────────►   "joy"
  "boredom"        ─────────────────────────────►   "neutral"
  "<|HAPPY|>"      ── strip markup → "happy" ───►   "joy"
  V=0.58, A=0.57   ── Binning (_VAL_HI=0.55) ──►   "joy"  ¹
  (no match)       ─────────────────────────────►   "other"

  ¹ audio-dim: V=0.58 is above _VAL_HI=0.55 → binned as "joy".
    Consider raising the threshold to 0.65 (audio-dim clusters near the middle
    for neutral speech, V≈0.55–0.62).

  seg["emotion_raw"] always keeps the original ("happiness", "boredom", …)
```

---

## Bundling speaker turns before scoring

Before predicted labels are compared with the GT, `evaluate_emotions_unified()` merges consecutive segments of the same speaker into one **speaker turn** and takes a **duration-weighted majority vote** of the segment labels:

```
  ASR-first (many short segments):        Diarize-first (segments close to turns):

  [SPEAKER_00, neutral, 5s]               [SPEAKER_00, neutral, 19s]
  [SPEAKER_00, joy,     3s]   ──bundle──► "neutral" (5+3+8 = 16s neutral vs 3s joy)
  [SPEAKER_00, neutral, 8s]
  [SPEAKER_01, neutral, 2s]  ──────────► "neutral"
  [SPEAKER_00, joy,     2s]  ──────────► "joy"

  → 3 speaker turns, n=3 — same as diarize-first
```

This makes **ASR-first and diarize-first directly comparable**: n is the number of detected speaker turns, not segments. A model that detects 4 turns instead of 3 pays for that in DER/WDER, not through an inflated n for emotions.

---

## Gaps in the mapping

| Class | text | audio (emo-DB) | audio-dim | fusion |
|---|:---:|:---:|:---:|:---:|
| joy | ✓ | ✓ (happiness) | ✓ (V+A binning) | ✓ |
| sadness | ✓ | ✓ | ✓ (V+A binning) | ✓ |
| anger | ✓ | ✓ | ✓ (V+A binning) | ✓ |
| neutral | ✓ | ✓ | ✓ (V+A binning) | ✓ |
| fear | ✓ | ✓ | **✗** (no equivalent) | **✗** |
| disgust | ✓ | ✓ | **✗** | **✗** |
| surprise | ✓ | **✗** (not in emo-DB) | **✗** | **✗** |

**What this means for GT annotation:** audio-dim and fusion can **never** get turns annotated as `fear`, `disgust` or `surprise` right, because these labels are outside what they can output. It says nothing about model quality.

**Recommendation:** either mark such turns as `uncertain` (they are then left out of the scoring) or limit the GT taxonomy to the four shared classes: **joy / sadness / anger / neutral**.

---

## Implementation

| Step | Where | What |
|---|---|---|
| Label normalisation | `pipeline/emotion/base.py` → `_COARSE_MAP` | Raw label → shared class; runs when writing to the segment |
| Valence/arousal binning | `cli/evaluate.py` → `_VAL_LO/HI`, `_ARO_LO/HI` | Continuous audio-dim values → neg/neu/pos and low/mid/high |
| Speaker turn bundling | `cli/evaluate.py` → `_speaker_turns()` | Merge consecutive segments of one speaker, majority vote |
| Fair evaluation | `cli/evaluate.py` → `evaluate_emotions_unified()` | One label per speaker turn, against the GT turn with the largest overlap |
| Segment-level evaluation (parallel) | `cli/evaluate.py` → `evaluate_emotions()` | Kept for comparisons within one model |
