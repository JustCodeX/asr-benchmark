# Anleitung

## Aufbau

```
Web-UI (api/app.py)  oder  CLI (cli/transcribe.py)
        │  ffmpeg: 16 kHz mono
        ▼
ASR-Backend (api/pipelines/) + Sprechertrennung (api/pyannote_worker.py)
        ▼
Wörter den Sprechern zuordnen (pipeline/speaker.py) → Metriken (cli/evaluate.py)
        ▼
optional Emotionen (pipeline/emotion/) → Transcriptions/
```

Die Abhängigkeiten der Backends widersprechen sich. Deshalb hat jedes ein eigenes Docker-Image oder eine eigene Conda-Umgebung.

## Modelle

| `--model` | Conda-Umgebung | Modell |
|---|---|---|
| `parakeet-int8`, `-fp16`, `-fp32` | `parakeettdt` | Parakeet TDT 0.6B v3 (ONNX) |
| `faster-whisper-de`, `-de-v2`, `-turbo` | `fasterwhisper` | Whisper large, zwei davon auf Deutsch nachtrainiert |
| `whisper-tiny`, `-base`, `-small`, `-medium` | `whisper-clean` | OpenAI Whisper |
| `stable-whisper-tiny`, `-base`, `-small`, `-medium` | `whisper-clean` | Whisper mit Wort-Zeitstempeln |
| `sensevoice-small` | `sensevoice` | Text und Emotion in einem Modell, für Deutsch kaum brauchbar |

## Einrichten ohne Docker

```bash
bash scripts/setup-native.sh
conda run -n fasterwhisper huggingface-cli login --token hf_dein_token
```

Nur ein Backend: `bash scripts/setup-native.sh faster-whisper`. Die Emotionserkennung kommt mit `bash scripts/setup-native.sh emotion sensevoice` dazu.

Eigene Umgebungen statt Conda gehen über `PARAKEET_PYTHON_BIN`, `FASTER_WHISPER_PYTHON_BIN`, `WHISPER_PYTHON_BIN`, `STABLE_WHISPER_PYTHON_BIN`, `EMOTION_PYTHON_BIN` und `SENSEVOICE_PYTHON_BIN`, jeweils mit dem Pfad zu Python.

## Kommandozeile

```bash
conda activate fasterwhisper
python cli/transcribe.py aufnahme.mp3 --model faster-whisper-de
```

| Option | Wirkung |
|---|---|
| `--diarize-first` | erst Sprecher trennen, dann je Redebeitrag transkribieren |
| `--no-diarize` | ohne Sprechertrennung |
| `--num-speakers N` | Sprecherzahl vorgeben |
| `--ground-truth DATEI` | gegen diese Referenz auswerten |
| `--emotion ART` | Emotion je Segment schätzen |

Ergebnis und Metriken landen in `Transcriptions/`. Alle Optionen zeigt `--help`.

Mehrere Aufnahmen als lesbare Transkripte (TXT, MD, HTML, PDF):

```bash
python cli/batch_transcribe.py a.mp3 b.mp3 --outdir ausgabe
```

Fertige Dateien werden beim Neustart übersprungen. PDF braucht Chrome oder Chromium.

## Referenzen

Zu `cli/audiofiles/clip.mp3` gehören zwei Dateien in `cli/groundtruth/`. `clip.txt` enthält den Text, eine Zeile je Redebeitrag:

```
[0.50s - 4.20s] SPEAKER_00: Guten Morgen, wie geht es Ihnen?
[4.60s - 6.10s] SPEAKER_01: Danke, gut.
```

`clip.rttm` enthält die Sprecherwechsel, mit Beginn und Dauer in Sekunden:

```
SPEAKER clip 1 0.500 3.700 <NA> <NA> SPEAKER_00 <NA> <NA>
SPEAKER clip 1 4.600 1.500 <NA> <NA> SPEAKER_01 <NA> <NA>
```

Am schnellsten geht es, ein Transkript erzeugen zu lassen und im Editor (`/editor`) zu korrigieren.

## Emotionserkennung

| `--emotion` | Grundlage |
|---|---|
| `text` | transkribierter Text |
| `audio` | Stimme, sieben Klassen |
| `audio-dim` | Stimme, Erregung und Valenz als Zahlen |
| `fusion` | Valenz aus dem Text, Erregung aus der Stimme |
| `sensevoice` | Emotions-Teil von SenseVoice |

Das ist ein Experiment: Die Labels sind maschinelle Schätzungen und nur an einem sehr kurzen Clip geprüft. Schlägt der Schritt fehl, bleibt das Transkript unverändert. Wie die Labels zusammengeführt werden, steht in [emotion-labels.md](emotion-labels.md).

## Protokoll per LLM

Mit `LLM_API_KEY`, `LLM_BASE_URL` und `LLM_MODEL` in `.env` schreibt die Oberfläche aus einem Transkript ein Protokoll. Jeder OpenAI-kompatible Endpunkt geht. Das Transkript wird dafür an diesen Anbieter geschickt. Ersetzt werden vorher nur die Namen, die du selbst einträgst. Der Prompt in `api/protocol_generator.py` ist auf Hilfeplan- und Klinikgespräche zugeschnitten und lässt sich dort anpassen.

## API

| Endpunkt | Zweck |
|---|---|
| `POST /transcribe` | Aufnahme hochladen, liefert `job_id` |
| `GET /progress/<job_id>` | Fortschritt |
| `POST /v1/audio/transcriptions` | synchron, OpenAI-kompatibel |
| `GET /health` | Status |

## Wenn etwas nicht geht

- **401 oder „gated“ bei der Sprechertrennung:** Token fehlt, oder die Bedingungen beider pyannote-Modelle sind nicht angenommen.
- **Langsam in Docker auf dem Mac:** Container kommen nicht an die Apple-GPU. Ohne Docker ist die Sprechertrennung schneller.
- **Port 5092 belegt:** Läuft schon ein anderes Profil?
- **Gerät erzwingen:** `TRANSCRIBE_DEVICE=cpu` voranstellen.
