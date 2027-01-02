# Guide

## How it works

```
Web UI (api/app.py)  or  CLI (cli/transcribe.py)
        │  ffmpeg: 16 kHz mono
        ▼
ASR backend (api/pipelines/) + speaker diarization (api/pyannote_worker.py)
        ▼
Assign words to speakers (pipeline/speaker.py) → metrics (cli/evaluate.py)
        ▼
optional emotions (pipeline/emotion/) → Transcriptions/
```

The backends have conflicting dependencies, so each one has its own Docker image or its own Conda environment.

## Models

| `--model` | Conda environment | Model |
|---|---|---|
| `parakeet-int8`, `-fp16`, `-fp32` | `parakeettdt` | Parakeet TDT 0.6B v3 (ONNX) |
| `faster-whisper-de`, `-de-v2`, `-turbo` | `fasterwhisper` | Whisper large, two of them fine-tuned on German |
| `whisper-tiny`, `-base`, `-small`, `-medium` | `whisper-clean` | OpenAI Whisper |
| `stable-whisper-tiny`, `-base`, `-small`, `-medium` | `whisper-clean` | Whisper with word timestamps |
| `sensevoice-small` | `sensevoice` | Text and emotion in one model, hardly usable for German |

## Setup without Docker

```bash
bash scripts/setup-native.sh
conda run -n fasterwhisper huggingface-cli login --token hf_your_token
```

For a single backend: `bash scripts/setup-native.sh faster-whisper`. Add emotion recognition with `bash scripts/setup-native.sh emotion sensevoice`.

To use your own environments instead of Conda, set `PARAKEET_PYTHON_BIN`, `FASTER_WHISPER_PYTHON_BIN`, `WHISPER_PYTHON_BIN`, `STABLE_WHISPER_PYTHON_BIN`, `EMOTION_PYTHON_BIN` and `SENSEVOICE_PYTHON_BIN` to the path of the Python in question.

## Command line

```bash
conda activate fasterwhisper
python cli/transcribe.py recording.mp3 --model faster-whisper-de
```

| Option | Effect |
|---|---|
| `--diarize-first` | separate speakers first, then transcribe each turn |
| `--no-diarize` | no speaker diarization |
| `--num-speakers N` | set the number of speakers |
| `--ground-truth FILE` | evaluate against this reference |
| `--emotion KIND` | estimate an emotion per segment |

Results and metrics go to `Transcriptions/`. `--help` lists all options.

Several recordings as readable transcripts (TXT, MD, HTML, PDF):

```bash
python cli/batch_transcribe.py a.mp3 b.mp3 --outdir output
```

Finished files are skipped when you run it again. PDF needs Chrome or Chromium.

## References

`cli/audiofiles/clip.mp3` needs two files in `cli/groundtruth/`. `clip.txt` holds the text, one line per turn:

```
[0.50s - 4.20s] SPEAKER_00: Guten Morgen, wie geht es Ihnen?
[4.60s - 6.10s] SPEAKER_01: Danke, gut.
```

`clip.rttm` holds the speaker turns, with start and duration in seconds:

```
SPEAKER clip 1 0.500 3.700 <NA> <NA> SPEAKER_00 <NA> <NA>
SPEAKER clip 1 4.600 1.500 <NA> <NA> SPEAKER_01 <NA> <NA>
```

The quickest way is to generate a transcript and correct it in the editor (`/editor`).

## Emotion recognition

| `--emotion` | Based on |
|---|---|
| `text` | transcribed text |
| `audio` | voice, seven classes |
| `audio-dim` | voice, arousal and valence as numbers |
| `fusion` | valence from the text, arousal from the voice |
| `sensevoice` | the emotion part of SenseVoice |

This is an experiment: the labels are machine estimates and were only checked on one very short clip. If the step fails, the transcript stays unchanged. [emotion-labels.md](emotion-labels.md) explains how the labels are merged.

## Protocol by LLM

With `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` in `.env`, the web UI writes a protocol (structured minutes) from a transcript. Any OpenAI-compatible endpoint works. The transcript is sent to that provider. Only the names you enter yourself are replaced first. The prompt in `api/protocol_generator.py` is in German, produces German protocols and is tailored to youth welfare and clinical meetings. You can change it there.

## API

| Endpoint | Purpose |
|---|---|
| `POST /transcribe` | upload a recording, returns a `job_id` |
| `GET /progress/<job_id>` | progress |
| `POST /v1/audio/transcriptions` | synchronous, OpenAI-compatible |
| `GET /health` | status |

## Troubleshooting

- **401 or "gated" during diarization:** the token is missing, or you have not accepted the terms of both pyannote models.
- **Slow in Docker on a Mac:** containers cannot use the Apple GPU. Diarization is faster without Docker.
- **Port 5092 in use:** is another profile already running?
- **Force a device:** put `TRANSCRIBE_DEVICE=cpu` in front of the command.
