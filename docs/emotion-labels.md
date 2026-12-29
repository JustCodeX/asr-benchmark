# Emotion Label Mapping — Vereinheitlichung der Backends

## Backend-spezifisch → gemeinsame Taxonomie

```
  TEXT                   AUDIO (emo-DB)      AUDIO-DIM            FUSION
  ChrisLalk/             padmalcom/          audeering/           text-Valenz
  German-Emotions        wav2vec2-emoDB      wav2vec2-msp-dim     + audio-dim-Arousal
  (GoEmotions, 27 Kl.)   (7 Kl.)            (kontinuierlich)     (4 Kl.)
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
  sad              ─┤    sad             ─┤                   │   (V-sign=-1,   │    Klassen
  grief            ─┤                    ─┘                   │    A low)       │    ─────────
  disappointment   ─┤                                         │                 │    joy
  remorse          ─┘                                         │                 │    sadness
                                                              │                 │    anger
  anger            ─┐    anger           ─┐  V<0.45 + A>0.55 ─┼► anger         │    fear
  angry            ─┤    angry           ─┤                   │   (V-sign=-1,   │    disgust
  annoyance        ─┤                    ─┘                   │    A high)      │    surprise
  disapproval      ─┘                                         │                 │    neutral
                                                              │                 │    other
  fear             ─┐    fear            ─┐  (kein direktes  ─┼► fear           │    uncertain
  fearful          ─┤    fearful         ─┤   Äquivalent)     │                 │
  nervousness      ─┤                    ─┘                   │                 │
  anxiety          ─┘                                         │                 │
                                                              │                 │
  disgust          ─┐    disgust         ─┐                  ─┼► disgust        │
  disgusted        ─┘                    ─┘                   │                 │
                                                              │                 │
  surprise         ─┐    (fehlt)          │  (kein direktes  ─┼► surprise       │
  surprised        ─┤                     │   Äquivalent)     │                 │
  realization      ─┤                     │                   │                 │
  confusion        ─┤                     │                   │                 │
  curiosity        ─┘                     │                   │                 │
                                          │                   │                 │
  neutral          ─┐    neutral         ─┐  0.45≤V≤0.65 ────┼► neutral        │
  boredom          ─┤    boredom         ─┤  oder A mid       │   (V-sign=0)    │
  embarrassment    ─┘                    ─┘                   │                 │
                                                              │                 │
  (kein Match)      ──── (kein Match)    ── (außerhalb)  ─────┴► other     ─────┘
                                                                  uncertain (GT-only,
                                                                  kein Scoring)
```

---

## Bewertungsfluss pro Segment

```
  Raw-Label              normalize_label()           seg["emotion"]
  "happiness"      ─────────────────────────────►   "joy"
  "boredom"        ─────────────────────────────►   "neutral"
  "<|HAPPY|>"      ── strip markup → "happy" ───►   "joy"
  V=0.58, A=0.57   ── Binning (_VAL_HI=0.55) ──►   "joy"  ¹
  (kein Match)     ─────────────────────────────►   "other"

  ¹ audio-dim: V=0.58 liegt über _VAL_HI=0.55 → binnt zu "joy".
    Ggf. Schwelle auf 0.65 anheben (audio-dim clustert bei neutraler Sprache
    nahe der Mitte, V≈0.55–0.62).

  seg["emotion_raw"] behält immer das Original ("happiness", "boredom", …)
```

---

## Sprecher-Turn-Bundling vor der Bewertung

Bevor Predicted-Labels gegen die GT verglichen werden, fasst `evaluate_emotions_unified()` konsekutive Segmente desselben Sprechers zu einem **Sprecher-Turn** zusammen und nimmt einen **dauer-gewichteten Majority-Vote** der Segment-Labels:

```
  ASR-first (viele feine Segmente):       Diarize-first (turn-nahe Segmente):

  [SPEAKER_00, neutral, 5s]               [SPEAKER_00, neutral, 19s]
  [SPEAKER_00, joy,     3s]   ──bundle──► "neutral" (5+3+8 = 16s neutral vs 3s joy)
  [SPEAKER_00, neutral, 8s]
  [SPEAKER_01, neutral, 2s]  ──────────► "neutral"
  [SPEAKER_00, joy,     2s]  ──────────► "joy"

  → 3 Sprecher-Turns, n=3 — identisch zu Diarize-first
```

Dadurch werden **ASR-first und Diarize-first direkt vergleichbar**: n ist die Anzahl erkannter Sprecher-Turns, nicht Segmente. Ein Modell das 4 statt 3 Turns erkennt, trägt diesen Fehler als DER/WDER — nicht als inflationierten Emotion-n.

---

## Lücken im Mapping

| Klasse | text | audio (emo-DB) | audio-dim | fusion |
|---|:---:|:---:|:---:|:---:|
| joy | ✓ | ✓ (happiness) | ✓ (V+A-Binning) | ✓ |
| sadness | ✓ | ✓ | ✓ (V+A-Binning) | ✓ |
| anger | ✓ | ✓ | ✓ (V+A-Binning) | ✓ |
| neutral | ✓ | ✓ | ✓ (V+A-Binning) | ✓ |
| fear | ✓ | ✓ | **✗** (kein Äquivalent) | **✗** |
| disgust | ✓ | ✓ | **✗** | **✗** |
| surprise | ✓ | **✗** (fehlt in emo-DB) | **✗** | **✗** |

**Konsequenz für die GT-Annotation:** Turns die als `fear`, `disgust` oder `surprise` annotiert werden, können von audio-dim und fusion strukturell **nie** korrekt getroffen werden — nicht weil die Modelle schlecht sind, sondern weil das Label außerhalb ihres Output-Raums liegt.

**Empfehlung:** Solche Turns entweder als `uncertain` markieren (werden dann aus dem Scoring herausgenommen) oder die GT-Taxonomie auf die vier gemeinsamen Klassen beschränken: **joy / sadness / anger / neutral**.

---

## Implementierung

| Schritt | Wo | Was |
|---|---|---|
| Label-Normalisierung | `pipeline/emotion/base.py` → `_COARSE_MAP` | Raw-Label → gemeinsame Klasse; läuft beim Schreiben ins Segment |
| Valenz/Arousal-Binning | `cli/evaluate.py` → `_VAL_LO/HI`, `_ARO_LO/HI` | Kontinuierliche audio-dim-Werte → neg/neu/pos bzw. low/mid/high |
| Sprecher-Turn-Bundling | `cli/evaluate.py` → `_speaker_turns()` | Konsekutive gleiche Sprecher zusammenfassen, Majority-Vote |
| Faire Evaluation | `cli/evaluate.py` → `evaluate_emotions_unified()` | Ein Label pro Sprecher-Turn, gegen GT-Turn mit größtem Overlap |
| Segment-level Eval (parallel) | `cli/evaluate.py` → `evaluate_emotions()` | Bisherige Variante bleibt für Within-Modell-Vergleiche erhalten |
