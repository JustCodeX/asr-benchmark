# asr-benchmark

Compares speech recognition models on German conversations, with speaker diarization and automatic evaluation (WER, CER, DER, WDER, runtime, memory). Comes with a web UI including a transcript editor, and a command line.

**Models:** Parakeet, Faster-Whisper, Whisper, Stable-Whisper, SenseVoice. **Diarization:** pyannote.

## What you need

- [Docker](https://www.docker.com/products/docker-desktop/) with Compose v2
- a free [Hugging Face token](https://huggingface.co/settings/tokens). The models come from there. For diarization, log in and accept the terms of [speaker-diarization-3.0](https://huggingface.co/pyannote/speaker-diarization-3.0) and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) once.

## Start

```bash
git clone https://github.com/JustCodeX/asr-benchmark.git
cd asr-benchmark
cp .env.example .env
docker compose --profile parakeet-cpu up --build
```

Before the last command, put your `HF_TOKEN` into `.env`. The web UI then runs at http://localhost:5092. The first run downloads the models and takes longer.

Other profiles: `faster-whisper-cpu`, `whisper-cpu`, `sensevoice-cpu`, or `-gpu` instead of `-cpu` with an NVIDIA card. Run only one at a time.

## Your own benchmark

Runs without Docker, so on a Mac the diarization can use the GPU. Needs [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/).

1. `bash scripts/setup-native.sh` sets up the environments.
2. Put audio files into `cli/audiofiles/` and references with the same name as `.txt` and `.rttm` into `cli/groundtruth/` ([format](docs/guide.md#references)).
3. `bash scripts/benchmark.sh` runs all combinations and writes a table.

## Results

Average over 167 minutes of German podcast with four voices each, Apple M1, each model in the order that gave the better WER ([all numbers](docs/results.md)):

| Model | Order | WER | DER | Runtime / audio length |
|---|---|---:|---:|---:|
| faster-whisper-de | speakers first, then text | **7.3 %** | 6.9 % | 1.35 |
| stable-whisper-small | text first, then speakers | 10.7 % | **4.2 %** | 0.80 |
| parakeet-int8 | speakers first, then text | 12.1 % | 5.1 % | **0.59** |
| whisper-small | text first, then speakers | 12.3 % | 5.7 % | 0.80 |

Audio and transcripts are not in the repo for copyright reasons.

## More

[Guide](docs/guide.md) (command line, emotion recognition, protocol by LLM, troubleshooting) · [Emotion labels](docs/emotion-labels.md)

The web UI has no login and is meant for your own computer only.

## Origin and license

Audio chunking, model loading, the API skeleton and the Dockerfiles are based on [parakeet-tdt-0.6b-v3-fastapi-openai](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai), a fork of [Shadowfita/parakeet-tdt-0.6b-v2-fastapi](https://github.com/Shadowfita/parakeet-tdt-0.6b-v2-fastapi) (GPL-3.0), and were heavily modified in 2026. This repo is therefore also under [GPL-3.0](LICENSE). The models have their own licenses.
