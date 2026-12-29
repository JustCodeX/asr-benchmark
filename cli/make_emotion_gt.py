#!/usr/bin/env python3
"""Bootstrap an emotion ground-truth *draft* for human validation.

Runs the existing emotion backends (text + audio-dim) over the **reference
turns** of an audio file's transcript GT (``cli/groundtruth/<stem>.txt``) and
writes a pre-filled ``cli/groundtruth/<stem>.emotion.tsv``. The proposed label
per turn follows the same fusion rule as ``--emotion fusion`` (valence sign from
the text model, arousal from audio-dim); the raw model signals are put into the
``evidence`` column so a human can sanity-check them.

The output is a **draft, not a verdict** — go through it and correct it. The
``evidence`` column's ``auto:`` hints should be replaced/augmented with real
paralinguistic observations: (lacht) (seufzt) VERSALIEN hm(bejahend) Pause (.).

    python cli/make_emotion_gt.py cli/audiofiles/clip.mp3
    python cli/make_emotion_gt.py path/to/audio.mp3 --force

Reuses the project pipeline (pipeline.audio, pipeline.emotion, the emotion conda
env via api.env_config). Heavy models run in the isolated 'emotion' env.
"""
import argparse
import copy
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root
sys.path.insert(0, str(Path(__file__).resolve().parent))         # cli/ (evaluate)

from huggingface_hub import get_token

from pipeline.audio import to_wav
from pipeline.emotion import annotate_emotions
from pipeline.emotion.fusion import _fuse, _valence_sign
from api.env_config import EMOTION_PYTHON
from evaluate import (_ARO_HI, _ARO_LO, _get_emotion_gt_path,
                      _get_ground_truth_txt_path, _parse_txt_file)

HF_TOKEN = os.environ.get("HF_TOKEN", "") or (get_token() or "")

_VAL_TOKEN = {-1: "neg", 0: "neu", 1: "pos"}

_LEGEND = (
    "# Emotions-Ground-Truth — {stem}  (AUTO-GENERIERTER ENTWURF — bitte validieren!)\n"
    "# Erzeugt von cli/make_emotion_gt.py aus den Backends text + audio-dim (Fusionsregel).\n"
    "# Vorausgefuellt sind nur emotion/valence/arousal als VORSCHLAG — beim Anhoeren korrigieren.\n"
    "# Die 'evidence'-Spalte ist absichtlich LEER: dort traegst DU menschliche, parasprachliche\n"
    "# Belege ein (Praxisbuch/GAT2): (lacht) (seufzt) (fluestert) | VERSALIEN=Betonung |\n"
    "# hm(bejahend) | Pause (.)/(..)/(...). Modell-Zahlen sind KEIN menschlicher Beleg.\n"
    "# Die '#hint:'-Zeilen unten sind NUR Orientierung (Modell-Rohsignale), NICHT Teil der GT.\n"
    "#   Zahlen-Legende: A = Arousal (Erregung/Aktivierung, 0-1, hoeher = aufgeregter/energiegeladener),\n"
    "#                   V = Valenz (angenehm<->unangenehm, 0-1, hoeher = positiver),\n"
    "#                   text = Grob-Label des Text-Modells. Binning fuer die Spalten:\n"
    "#                   valence <0.45=neg / >0.55=pos / sonst neu ; arousal <0.45=low / >0.55=high / sonst mid.\n"
    "# Wenn validiert: als cli/groundtruth/{stem}.emotion.tsv speichern (das laedt die Pipeline).\n"
)
_COL_HEADER = "start\tend\tspeaker\temotion\tvalence\tarousal\tevidence\n"


def _bin_arousal(a) -> str:
    if not isinstance(a, (int, float)):
        return "?"
    return "low" if a < _ARO_LO else "high" if a > _ARO_HI else "mid"


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-fill an emotion ground-truth draft for validation.")
    ap.add_argument("audio")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing emotion GT even if it already has manual annotations")
    args = ap.parse_args()

    audio = str(Path(args.audio).expanduser())
    txt_path = _get_ground_truth_txt_path(audio)
    turns = _parse_txt_file(txt_path)["turns"]
    if not turns:
        sys.exit(f"Keine Referenz-Turns gefunden: {txt_path}\n"
                 f"(braucht <stem>.txt mit Zeilen '[start s - end s] SPEAKER: text')")

    # Write to a NEW, clearly-named draft file — never touch the canonical
    # <stem>.emotion.tsv (the human/validated GT the pipeline loads). Anchor it
    # next to the reference-turn GT (txt_path) so the draft always lands in the
    # real groundtruth/ folder, even when no validated .emotion.tsv exists yet
    # (_get_emotion_gt_path's fallback would otherwise point at the audio dir).
    out_path = txt_path.with_name(f"{Path(audio).stem}.emotion.auto.tsv")
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} existiert bereits — mit --force neu erzeugen (loescht nichts anderes).")

    print(f"Referenz-Turns: {len(turns)} aus {txt_path}")
    print("Lade Emotion-Backends (text + audio-dim) im 'emotion'-Env ...")
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "input.wav")
        to_wav(audio, wav)
        base = {"segments": [
            {"id": i, "start": t["start"], "end": t["end"], "speaker": t["speaker"], "text": t["text"]}
            for i, t in enumerate(turns)
        ]}
        text_res = annotate_emotions(copy.deepcopy(base), wav, "text",
                                     python_bin=EMOTION_PYTHON, hf_token=HF_TOKEN, upload_dir=tmp)
        dim_res = annotate_emotions(copy.deepcopy(base), wav, "audio-dim",
                                    python_bin=EMOTION_PYTHON, hf_token=HF_TOKEN, upload_dir=tmp)

    rows, hints = [], []
    for i, t in enumerate(turns):
        text_coarse = str(text_res["segments"][i].get("emotion") or "neutral")
        dscores = dim_res["segments"][i].get("emotion_scores") or {}
        a, v = dscores.get("arousal"), dscores.get("valence")
        v_sign = _valence_sign(text_coarse)
        emotion = _fuse(v_sign, a) if isinstance(a, (int, float)) else (text_coarse if v_sign else "neutral")
        # data row: only the proposal — evidence stays EMPTY for human paralinguistic notes
        rows.append("\t".join([
            f"{t['start']:.2f}", f"{t['end']:.2f}", t["speaker"],
            emotion, _VAL_TOKEN[v_sign], _bin_arousal(a),
        ]))
        # machine signals as an orientation-only comment (NOT gold evidence)
        sig = f"text={text_coarse}"
        if isinstance(a, (int, float)):
            sig += f" audio-dim A={a:.2f}"
        if isinstance(v, (int, float)):
            sig += f" V={v:.2f}"
        hints.append(f"#hint: [{t['start']:.2f}-{t['end']:.2f}s] {t['speaker']}: {sig}  "
                     f"-> Vorschlag {emotion}/{_VAL_TOKEN[v_sign]}/{_bin_arousal(a)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = _LEGEND.format(stem=Path(audio).stem) + "\n".join(hints) + "\n" + _COL_HEADER + "\n".join(rows) + "\n"
    out_path.write_text(body, encoding="utf-8")

    print(f"\nEntwurf geschrieben: {out_path}  ({len(rows)} Turns)")
    for h in hints:
        print("  " + h[len("#hint: "):])
    print(f"\n→ emotion/valence/arousal pruefen/korrigieren, 'evidence' mit menschlichen Belegen fuellen,")
    print(f"  dann als {_get_emotion_gt_path(audio).name} speichern (das laedt die Pipeline bei --emotion).")


if __name__ == "__main__":
    main()
