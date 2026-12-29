# asr-benchmark

Vergleicht Spracherkennungs-Modelle auf deutschen Gesprächen, mit Sprechertrennung und automatischer Auswertung (WER, CER, DER, WDER, Laufzeit, Speicher). Dazu gehören eine Web-Oberfläche mit Transkript-Editor und eine Kommandozeile.

**Modelle:** Parakeet, Faster-Whisper, Whisper, Stable-Whisper, SenseVoice. **Sprechertrennung:** pyannote.

## Was du brauchst

- [Docker](https://www.docker.com/products/docker-desktop/) mit Compose v2
- einen kostenlosen [Hugging-Face-Token](https://huggingface.co/settings/tokens). Von dort kommen die Modelle. Für die Sprechertrennung musst du eingeloggt einmal die Bedingungen von [speaker-diarization-3.0](https://huggingface.co/pyannote/speaker-diarization-3.0) und [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) annehmen.

## Start

```bash
git clone https://github.com/JustCodeX/asr-benchmark.git
cd asr-benchmark
cp .env.example .env
docker compose --profile parakeet-cpu up --build
```

Vor dem letzten Befehl `HF_TOKEN` in `.env` eintragen. Danach läuft die Oberfläche auf http://localhost:5092. Der erste Lauf lädt die Modelle und dauert länger.

Weitere Profile: `faster-whisper-cpu`, `whisper-cpu`, `sensevoice-cpu`, mit NVIDIA-Karte jeweils `-gpu`. Immer nur eins gleichzeitig.

## Eigener Benchmark

Läuft ohne Docker, auf dem Mac nutzt die Sprechertrennung dann auch die GPU. Braucht [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/).

1. `bash scripts/setup-native.sh` richtet die Umgebungen ein.
2. Audios nach `cli/audiofiles/` legen, Referenzen gleichen Namens als `.txt` und `.rttm` nach `cli/groundtruth/` ([Format](docs/anleitung.md#referenzen)).
3. `bash scripts/benchmark.sh` rechnet alle Kombinationen und schreibt eine Tabelle.

## Ergebnisse

Mittel über 167 Minuten Podcast mit je vier Stimmen, Apple M1, jeweils die Reihenfolge mit dem besseren WER ([alle Zahlen](docs/ergebnisse.md)):

| Modell | Reihenfolge | WER | DER | Rechenzeit / Audiolänge |
|---|---|---:|---:|---:|
| faster-whisper-de | erst Sprecher, dann Text | **7,3 %** | 6,9 % | 1,35 |
| stable-whisper-small | erst Text, dann Sprecher | 10,7 % | **4,2 %** | 0,80 |
| parakeet-int8 | erst Sprecher, dann Text | 12,1 % | 5,1 % | **0,59** |
| whisper-small | erst Text, dann Sprecher | 12,3 % | 5,7 % | 0,80 |

Audios und Transkripte liegen aus Urheberrechtsgründen nicht im Repo.

## Mehr

[Anleitung](docs/anleitung.md) (Kommandozeile, Emotionserkennung, Protokoll per LLM, Fehlersuche) · [Emotions-Labels](docs/emotion-labels.md)

Die Oberfläche hat keine Anmeldung und ist nur für den eigenen Rechner gedacht.

## Herkunft und Lizenz

Audio-Zerlegung, Modell-Laden, API-Grundgerüst und Dockerfiles gehen auf [parakeet-tdt-0.6b-v3-fastapi-openai](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai) zurück, einen Fork von [Shadowfita/parakeet-tdt-0.6b-v2-fastapi](https://github.com/Shadowfita/parakeet-tdt-0.6b-v2-fastapi) (GPL-3.0), und wurden 2026 stark verändert. Deshalb steht auch dieses Repo unter [GPL-3.0](LICENSE). Die Modelle haben eigene Lizenzen.
