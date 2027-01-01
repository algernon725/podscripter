# CLI Specification

argparse arguments, exit codes, logging configuration, and environment variables for `podscripter.py`.

Related: [Pipeline architecture](pipeline.md) | [Troubleshooting history](../troubleshooting/history.md) | [AGENTS.md hub](../../AGENTS.md)

## CLI flags (argparse in `podscripter.py`)

- `--output_dir <dir>` — required.
- `--language <code>|auto` — default `auto`. Any Whisper code (`faster_whisper.tokenizer._LANGUAGE_CODES`); an unknown code is rejected by `validate_language_code()` before any model loads (exit 2). Codes outside `language_support.TAILORED_LANGUAGES` run in generic mode, reported in the parameters banner.
- `--output_format {txt|srt|vtt}` — default `txt`. Any other value raises `InvalidInputError` (exit 2) from the library API too.
- `--single` — bypass manual chunking (single-call transcription).
- `--model {tiny,base,small,medium,large,large-v2,large-v3}` — default `medium`. Precedence: CLI > `WHISPER_MODEL` env > default.
- `--translate` — Whisper `task=translate`; punctuation uses English rules.
- `--compute-type {auto,int8,int8_float16,int8_float32,float16,float32}` — default `auto`.
- `--beam-size <int>` — beam size for decoding; default 3.
- `--cpu-threads <int>` — CPU threads for Whisper/CTranslate2 (`intra_threads`); must be >= 1. Default: auto-detect. Precedence: CLI > `OMP_NUM_THREADS` env > detected logical cores. Invalid values are rejected by argparse (exit 2).
- `--no-vad` — disable VAD filtering (default: enabled).
- `--vad-speech-pad-ms <int>` — padding in ms when VAD is enabled; default 200.
- `--dump-raw` — also write raw Whisper output to `<basename>_raw.txt` in `--output_dir`.
- `--enable-diarization` — enable speaker diarization (default: disabled).
- `--min-speakers <int>` — minimum speakers for diarization (optional; auto-detect by default).
- `--max-speakers <int>` — maximum speakers for diarization (optional; auto-detect by default).
- `--hf-token <str>` — Hugging Face token for first-time model download.
- `--device {cpu,cuda}` — experimental; device for Whisper and diarization. Default: `cpu`. `cuda` also means an AMD GPU in the `Dockerfile.rocm` image. On a GPU, `--compute-type auto` means `float16`. A missing or failing GPU logs a warning and that step runs on the CPU. The start banner's `GPU:` line says whether, and for which steps, a GPU is used.
- `--diarization-device {cpu,cuda}` — experimental; device for diarization only. Default: same as `--device`.
- `--dump-diarization` — write diarization debug dump to `<basename>_diarization.txt` (requires `--enable-diarization`).
- `--dump-merge-metadata` — write merge provenance to `<basename>_merges.txt`.
- `--quiet` / `--verbose` / `--debug` — mutually exclusive; default `--verbose`. `--debug` shows detailed sentence-splitting decisions including speaker segment tracking.

## Exit codes and typed exceptions

Raise typed exceptions at the source and handle them centrally in the CLI:
- `InvalidInputError`
- `ModelLoadError`
- `TranscriptionError`
- `OutputWriteError`

Exit codes:
- `2` = input error (including an unknown `--language` code)
- `3` = model load error
- `4` = transcription error
- `5` = output write error
- `1` = unexpected error

## Logging

- Use a single logger named `podscripter`, configured in `podscripter.py`.
- Levels controlled by the mutually-exclusive CLI flags:
  - `--quiet` -> ERROR (minimal output)
  - `--verbose` -> INFO (default; informative lifecycle logs)
  - `--debug` -> DEBUG (detailed sentence-splitting decisions, speaker tracking, connector-word evaluations)
- Debug messages use `logger.debug()` and include:
  - Speaker segment conversions (boundaries -> chars -> words)
  - Connector-word evaluations with speaker-continuity checks
  - Sentence-ending decisions at every potential boundary
- Replace ad-hoc prints with `logger.info/warning/error/debug`.
- The SRT/VTT path logs a normalization summary (trimmed cues, max/total seconds) when writing subtitles.

## Environment variables

- `HF_HOME` — Hugging Face cache root (avoid deprecated `TRANSFORMERS_CACHE`). See [pipeline caching](pipeline.md#model-caching-strategy).
- `HF_HUB_OFFLINE=1` — prefer offline use with warm caches (avoids 429 rate limits) for tests/runs.
- `HF_TOKEN` — alternative to `--hf-token` for diarization model download. Precedence: CLI flag > environment variable.
- `WHISPER_MODEL` — default model; overridden by the `--model` flag. Precedence: CLI > `WHISPER_MODEL` env > default.
- `OMP_NUM_THREADS` — respected as the Whisper CPU thread count when `--cpu-threads` is not given; overridden by the flag. An invalid value (non-integer or < 1) is warned about and ignored in favor of the detected core count. podscripter no longer sets this variable itself (it did until v0.11.0, where the write was both a no-op for torch/OpenBLAS and a clobber of user intent).
- Test overrides for local iteration:
  - `PODSCRIPTER_TEST_MODEL=small` — speed up development runs.
  - `PODSCRIPTER_TEST_FIXTURES_PATTERN="en/*short*"` — filter audio fixtures.
  - `RUN_DIARIZATION=1` — enable diarization-path tests in the suite.
