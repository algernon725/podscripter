# podscripter

![podscripter](docs/podscripter-logo.jpeg)

## Overview

`podscripter` is a lightweight tool designed to transcribe audio using OpenAI's Whisper model inside a Docker container. It supports multiple languages with automatic language detection, including English (`en`), Spanish (`es`), French (`fr`), and Portuguese (`pt`). 

`podscripter` enables users to generate accurate transcriptions locally, making it perfect for learning platforms where text and audio integration can boost comprehension.

---

## Features

- **Local Processing**: No API keys or usage limits, run everything on your own machine.
- **Dockerized Environment**: Easily install and run the tool in an isolated container.
- **Flexible Input**: Supports both audio files (MP3, WAV, etc.) and video files (MP4, etc.).
- **Multiple Output Formats**: Choose between TXT (sentence-separated), SRT or VTT (subtitles).
- **Automatic Language Detection**: Automatically detects the language of your audio content by default.
- **Language Support**: tailored processing for English (en), Spanish (es), French (fr), Portuguese (pt) and experimental German (de). Every other Whisper language is transcribed in generic mode, which keeps Whisper's own punctuation and capitalization.
- **Sentence Formatting**: Keeps Whisper's own punctuation and splits the text into sentences at speaker changes and Whisper's segment boundaries. Names and places keep the casing Whisper gives them.
- **Optional Speaker Diarization**: Detect speaker changes for improved sentence boundaries in multi-speaker content (interviews, conversations, podcasts).
- **Optional AMD GPU Support (experimental)**: A 32-minute episode with speaker diarization took about 2 minutes on a Radeon AI PRO R9700, instead of 7.5 minutes on the processor. See [AMD GPU](#optional-amd-gpu-experimental).
- **Batch Processing**: Transcribe multiple files using simple shell loops.
- **Powered by Whisper**: Uses OpenAI's Whisper model for accurate speech recognition.
- **Hugging Face Integration**: Leverages Hugging Face models and caches for local, offline workflows.

---

## Quickstart

Minimal setup and a single run:

```bash
# Build image
docker build -t podscripter .

# Create cache folders (first time only)
mkdir -p audio-files models/huggingface

# Transcribe one file (TXT output). Replace example.mp3 with your file.
docker run --rm \
  -v $(pwd):/app \
  -v $(pwd)/models/huggingface:/root/.cache/huggingface \
  -v $(pwd)/audio-files:/app/audio-files \
  podscripter python3 /app/podscripter.py \
  /app/audio-files/example.mp3 --output_dir /app/audio-files
```

Notes:
- Compute type defaults to `auto` (no CLI needed).
- VAD is enabled by default. You can disable it with `--no-vad` or adjust padding with `--vad-speech-pad-ms <int>`.

---

## Requirements

- Docker-compatible system (Mac, Linux, Windows with WSL). Podman works too, and is the recommended runtime on Bazzite and other Fedora Atomic distributions.

---

## Installation

### 1. Install Prerequisites

Make sure you have the following tools installed on your system:

- [Docker](https://www.docker.com) — need help installing? See the beginner guide: [Docker installation for Windows, macOS, Ubuntu, and Bazzite](docs/docker-installation.md)
- [Git](https://git-scm.com/downloads)

>🐧 **On Bazzite (or another Fedora Atomic distro)**: use the preinstalled [Podman](https://podman.io) instead of Docker. Substitute `podman` for `docker` in every command below, and append `:z` to each `-v` mount so SELinux allows the container to use the folder. Also run `chcon -Rt container_file_t audio-files` after adding audio from the host, or the container gets `Permission denied` on it. See [the Bazzite section of the install guide](docs/docker-installation.md#bazzite-and-other-fedora-atomic-distros) for the full commands.

### 2. Clone the Repository

Open a terminal and run:
  ```bash
  git clone https://github.com/algernon725/podscripter.git
  cd podscripter
  ```

### 3. Set Up Required Folders

Create folders to store audio files and model data:
  ```bash
  mkdir -p audio-files
  mkdir -p models/huggingface
  ```

This creates the folder used to cache models:
- `models/huggingface/` - Hugging Face cache (includes Faster-Whisper model repos and pyannote diarization models)

### 4. Build the Docker Image

Build the container image that will run the transcription tool:
  ```bash
  docker build -t podscripter .
  ```

### 5. Start the Docker Container

Run the container and mount the folders you just created:
  ```bash
  docker run -it \
    -v $(pwd)/models/huggingface:/root/.cache/huggingface \
    -v $(pwd)/audio-files:/app/audio-files \
    podscripter
  ```
This opens an interactive terminal inside the container. You'll run all transcription commands from here.

**Alternative: Use the caching script**
  ```bash
  ./docker-run-with-cache.sh
  ```

>💡 **Model Caching**: The first run will download models (~1-2 GB). Subsequent runs will use cached models for faster startup.

### Optional: AMD GPU (experimental)

You don't need a GPU: podscripter runs on the processor by default. If you have an AMD graphics card on Linux, you can build a second image that runs transcription and speaker diarization on it:
  ```bash
  podman build -f Dockerfile.rocm -t podscripter-rocm .
  ```
This image is large (about 16 GB) and needs extra options to reach the card. The [AMD GPU guide](docs/rocm-experiment.md) has the full command. Then add `--device cuda` when you transcribe.

It has been tested on one card, a Radeon AI PRO R9700, with Podman on Bazzite. If the GPU is missing or fails, podscripter shows a warning and uses the processor.

## Usage

### Basic Usage

From inside the Docker Container, run:

```bash
python podscripter.py <media_file> --output_dir <output_dir> \
  [--language <code>|auto] [--output_format {txt|srt|vtt}] [--single] \
  [--compute-type {auto,int8,int8_float16,int8_float32,float16,float32}] \
  [--beam-size <int>] [--cpu-threads <int>] \
  [--no-vad] [--vad-speech-pad-ms <int>] \
  [--enable-diarization] [--min-speakers <int>] [--max-speakers <int>] \
  [--hf-token <str>] [--device {cpu,cuda}] [--diarization-device {cpu,cuda}] \
  [--quiet|--verbose|--debug]
```

**Example:**

To transcribe example.mp3 using default settings (auto-detect language, txt output):

```bash
python podscripter.py audio-files/example.mp3 --output_dir audio-files
```

**Example with video file:**

To transcribe example.mp4:

```bash
python podscripter.py audio-files/example.mp4 --output_dir audio-files
```

## Examples

One example per scenario to keep things concise.

**TXT (default, auto-detect language)**
```bash
python podscripter.py audio-files/example.mp3 --output_dir audio-files
```

**SRT (subtitles)**
```bash
python podscripter.py audio-files/example.mp3 --output_dir audio-files --output_format srt
```

**VTT (WebVTT subtitles)**
```bash
python podscripter.py audio-files/example.mp3 --output_dir audio-files --output_format vtt
```
Same cues and timing as SRT. Use VTT for captions in a web page's `<audio>`/`<video>` player (browsers support only WebVTT in `<track>`) or for podcast platforms that ask for a `.vtt` transcript.

**Single-call (no manual chunking)**
```bash
python podscripter.py audio-files/example.mp3 --output_dir audio-files --single
```
Use `--single` if your hardware can handle longer files in a single call for best context continuity. Default mode uses overlapped chunking with VAD.

**With speaker diarization (interviews/conversations)**

Speaker diarization improves sentence boundaries by detecting when speakers change. First-time setup requires accepting model terms and creating a Hugging Face token:

**Setup (first time only):**
1. **Accept model licenses** (required before token will work):
   - Visit https://huggingface.co/pyannote/speaker-diarization-community-1
   - Click "Agree and access repository"

2. **Create a Hugging Face token**:
   - Go to https://huggingface.co/settings/tokens
   - Click "New token"
   - Choose **"Read"** permission (not "Write")
   - Give it a name (e.g., "podscripter-diarization")
   - Copy the token

3. **Use the token**:
```bash
python podscripter.py audio-files/interview.mp3 --output_dir audio-files \
  --enable-diarization --hf-token YOUR_TOKEN_HERE
```

Or set as environment variable (recommended):
```bash
export HF_TOKEN=YOUR_TOKEN_HERE
python podscripter.py audio-files/interview.mp3 --output_dir audio-files \
  --enable-diarization
```

After first successful download, models are cached in `models/huggingface/` and subsequent runs don't need the token.

### Expected output snippets

English (TXT):
```text
Hello everyone, welcome to our show!
Today, we’re going to talk about travel tips.
```

Spanish (TXT):
```text
Hola a todos, ¡bienvenidos a Españolistos!
Hoy vamos a hablar de algunos consejos de viaje.
```

## Options

| Argument             | Description |
| -------------------- | ----------- |
| `media_file`         | Path to the audio or video file (e.g. `audio-files/example.mp3` or `audio-files/example.mp4`) |
| `--output_dir`       | Directory where the transcription file will be saved |
| `--language`         | Any Whisper language code. Tailored: `en`, `es`, `fr`, `pt` (`de` experimental); others run in generic mode. An unknown code exits with status 2. Default `auto` (auto-detect) |
| `--output_format`    | Output format: `txt`, `srt` or `vtt` (default `txt`) |
| `--single`           | Bypass manual chunking and process the full file in one call |
| `--compute-type`     | Compute type for faster-whisper: `auto`, `int8`, `int8_float16`, `int8_float32`, `float16`, `float32` (default `auto`) |
| `--beam-size`        | Beam size for decoding (default `3`) |
| `--cpu-threads`      | CPU threads for transcription (default: auto-detected core count; `OMP_NUM_THREADS` is honored when set) |
| `--no-vad`           | Disable VAD filtering (default: VAD enabled) |
| `--vad-speech-pad-ms`| Padding in milliseconds when VAD is enabled (default `200`) |
| `--enable-diarization` | Enable speaker diarization for improved sentence boundaries (default: disabled) |
| `--min-speakers`     | Minimum number of speakers (optional, auto-detect if not specified) |
| `--max-speakers`     | Maximum number of speakers (optional, auto-detect if not specified) |
| `--hf-token`         | Hugging Face token for pyannote models (required for first-time download) |
| `--device`           | Experimental. Where transcription and speaker diarization run: `cpu` (default) or `cuda` (GPU). AMD GPUs need the image built from `Dockerfile.rocm`: see the [setup guide](docs/rocm-experiment.md). If the GPU is missing or fails, it falls back to the CPU |
| `--diarization-device` | Experimental. Where speaker diarization alone runs: `cpu` or `cuda` (default: same as `--device`) |
| `--quiet`/`--verbose`/`--debug` | Log verbosity: `--quiet` suppresses output, `--verbose` is default, `--debug` shows detailed sentence splitting decisions |


## Supported Languages

PodScripter accepts any language Whisper supports, either auto-detected or set with `--language`. Each language is processed in one of two modes:

- **Tailored** — language-specific sentence-splitting rules (plus punctuation rules for Spanish), with tests:

  | Language | Code | Language | Code |
  |----------|------|----------|------|
  | English  | `en` | Spanish  | `es` |
  | French   | `fr` | Portuguese | `pt` |
  | German (experimental) | `de` | | |

  Portuguese covers both Brazilian and European variants under the single `pt` code.

- **Generic** — every other language (Italian, Russian, Japanese, …). The transcript keeps Whisper's own punctuation and capitalization, laid out in sentences and paragraphs, and no language-specific rule is applied. The run's parameter banner says so, e.g. `Language: it (generic — no language-specific processing)`.

Speaker diarization (`--enable-diarization`) is purely acoustic and works the same for every language.

## Development

See `tests/README.md` for details on running tests, including the opt-in
EN/ES/FR real-audio regression corpus (Tier 1) and the Tier 2 quality benchmarks.

## Batch Transcription: All Media Files

To transcribe all `.mp3` and `.mp4` files in the audio-files folder with auto-detection (default), run this from inside the container:

  ```bash
  for f in audio-files/*.{mp3,mp4}; do
    python podscripter.py "$f" --output_dir audio-files
  done
  ```

## Why Use This?
When learning a new language, especially through podcasts, having accurate, aligned transcriptions is essential for comprehension and retention. Many language learning apps impose monthly transcription limits or rely on cloud-based AI. This tool gives you full control over your data, with no recurring costs, and the power of Whisper, all on your own hardware.

## Model Caching

Podscripter caches models locally to avoid repeated downloads. Cache locations are created during Installation → "Set Up Required Folders" and are mounted into the container in the run commands above. In short:

- Faster-Whisper (Whisper) models are cached via the Hugging Face Hub under `models/huggingface/` (look for `hub/` entries like `Systran/faster-whisper-*`)
- Pyannote (speaker diarization) under `models/huggingface/` (pyannote.audio 4.x uses `HF_HOME`)

Note: When the caches are warm you may set `HF_HOME` and/or `HF_HUB_OFFLINE=1` to run fully offline.

**To clear cache and re-download models:**
```bash
rm -rf models/huggingface/*
```

## Output
Transcriptions are saved as sentence-separated `.txt`, or as `.srt` or `.vtt` subtitles

---

## Troubleshooting

- HTTP 429 (rate limiting) during model loads: ensure cache volumes are mounted; the app prefers offline when caches exist. If needed, set `HF_HOME` and consider `HF_HUB_OFFLINE=1` inside the container when caches are warm.
