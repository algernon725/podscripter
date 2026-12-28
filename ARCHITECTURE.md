# PodScripter Architecture

PodScripter transcribes audio/video into punctuated, readable text and SRT/VTT subtitles. It uses Faster-Whisper for ASR, keeps Whisper's punctuation, and applies rule-based sentence splitting and formatting. The system is designed to run entirely in Docker with model caches mounted for reproducibility and offline operation.

> This document is the canonical, human-facing architecture overview. For dense, agent-oriented quick references see the `.agent/` files: [pipeline.md](.agent/architecture/pipeline.md) (caching, mounts, orchestration, diarization), [cli-spec.md](.agent/architecture/cli-spec.md) (flags, exit codes, logging), and [history.md](.agent/troubleshooting/history.md) (bug history, edge cases, testing). When the pipeline changes, update both this file and `.agent/architecture/pipeline.md`.

## System context

- **Inputs**: Audio/video files (e.g., MP3, MP4, WAV)
- **Outputs**: Plain text (`.txt`) or subtitles (`.srt`, `.vtt`)
- **Primary dependencies**:
  - Faster-Whisper (ASR)
  - pyannote.audio (optional speaker diarization)
  - pydub (chunking)
- **Runtime**: Docker container; model caches bound via volumes

## Goals and non-goals

- **Goals**
  - Accurate, readable transcripts across EN/ES/FR/PT (primary). DE is now considered experimental while project focus shifts to romance languages, but all German code paths remain in place and continue to function.
  - Deterministic runs via containerization and caching
  - CPU-friendly defaults with support for long audio
  - Generalizable punctuation/formatting improvements over one-off fixes
  - Comprehensive domain protection (single and compound TLDs) to preserve URLs/websites in transcriptions
  - Spanish false domain prevention through centralized exclusion lists
  - Spanish-only `.de` and `.es` exclusion: `.de` and `.es` TLDs are ignored in Spanish to avoid false positives with common words "de" (preposition) and "es" (verb "is") (e.g., `tratada.de` → `tratada. de`, `naturales.es` → `naturales. es`)
  - Popular-only TLD list: only commonly-used TLDs are included (`com|net|org|co|es|io|edu|gov|uk|us|ar|mx|de|fr|br|ca|au`); obscure TLDs removed to prevent false positives (e.g., `.it` conflicting with English "it" in "Escucha.it", `.in` conflicting with English "in")
- **Non-goals**
  - End-to-end cloud service or hosted UI
  - Perfect linguistic analysis for all languages
  - Arbitrary output formats beyond TXT/SRT/VTT

## High-level architecture

```mermaid
flowchart TD
  subgraph infra["Runtime & Infra"]
    Dock["Docker Container"]
    ModelCache["Local Model Cache"]
    Storage["Output Dir / Temp Storage"]
  end

  subgraph ingestion["Ingestion"]
    Upload["User Upload: mp3/mp4/..."]
  end

  Upload --> Pre["Preprocessing"]

  Pre --> Chunking["Chunking"]
  Chunking --> Chunks["Chunks with overlap"]

  subgraph asr["ASR Layer"]
    FW["WhisperModel (faster-whisper)"]
    LangDetect["Language Detection (from Whisper info)"]
    ASRraw["Raw ASR Segments"]
  end
  Chunks --> FW
  FW --> ASRraw
  FW --> LangDetect

  subgraph post["Postprocessing"]
    Dedup["Dedupe + Global Timestamps"]
    Punct["Punctuation + Sentence Assembly (helpers in punctuation_restorer.py)"]
    Format["Formatting: txt / srt / vtt"]
  end

  ASRraw --> Dedup --> Punct --> Format --> Storage

  subgraph agent["Agent / Orchestration"]
    CLI["CLI Entrypoint"]
    Orch["Orchestrator / Agent"]
    Config["Config & Flags"]
    Tests["Unit + Integration Tests"]
  end

  Dock --> FW
  Dock --> Orch
  Dock --> Tests
  ModelCache --> FW
  Config --> Orch
  CLI --> Orch
  Orch --> Chunking
  Orch --> FW
  Orch --> post
  Tests --> Orch

  Storage --> User["User Download"]
```

## Data flow

1. Pre-validate input/output paths and clean leftover chunk files.
2. If not `--single`, split media into ~480s chunks with ~3s overlap.
3. Transcribe (Faster-Whisper) with optional VAD and `initial_prompt` continuity; obtain language (if auto).
4. Convert per-chunk timestamps to global, dedupe overlap, accumulate raw text.
5. Restore punctuation and assemble sentences via `restore_punctuation()` → `_split_and_punctuate()`, which drives `SentenceSplitter` for boundaries; then `SentenceFormatter` for merges (ellipsis/domain-aware).
6. Write TXT, SRT or VTT.

## Components and responsibilities

- **CLI and Orchestrator** (`podscripter.py`)
  - Parse args; validate paths
  - Choose single-call vs chunked mode
  - Manage model load, model selection, translation task, VAD settings, continuity prompts
  - Write outputs (TXT/SRT/VTT)
  - Optional raw debug dump when `--dump-raw` is set: writes `<basename>_raw.txt` containing detected language (if auto), task, segment count, and per-segment timings/text
  - Optional merge metadata dump when `--dump-merge-metadata` is set: writes `<basename>_merges.txt` with merge provenance (v0.5.0+)

- **Chunking**
  - `_split_audio_with_overlap(media_file, chunk_length_sec=480, overlap_sec=3)` using pydub
  - Generates chunk files and metadata for alignment

- **ASR (Faster-Whisper)**
  - `_transcribe_file(...)` → `WhisperModel.transcribe`
  - Returns segments and info (e.g., detected language)
  - Sets `task=translate` when `--translate` is provided; info logs include the selected task in CLI

- **Alignment and deduplication**
  - `_accumulate_segments(...)` and `_dedupe_segments(...)`
  - Globalize timestamps and remove overlap duplicates

- **Speaker Diarization** (`speaker_diarization.py`) - Optional
  - `diarize_audio(...)` performs speaker detection using pyannote.audio
  - `_extract_speaker_boundaries(...)` extracts speaker change timestamps; returns both filtered boundaries and detailed `BoundaryInfo` for debugging
  - `_merge_boundaries(...)` merges speaker and Whisper boundaries with deduplication
  - `write_diarization_dump(...)` writes comprehensive debug file with raw segments, boundary analysis, and merge details
  - Boundaries represent high-confidence sentence break hints
  - Debug dump (`--dump-diarization`) aids troubleshooting when speaker changes don't trigger sentence breaks

- **Sentence Splitting** (`sentence_splitter.py`) - NEW in v0.4.0
  - **Unified `SentenceSplitter` class**: Consolidates all sentence boundary logic
  - Tracks punctuation provenance (Whisper vs our logic)
  - Coordinates speaker context with punctuation decisions
  - Supports multiple splitting modes (semantic, punctuation, hybrid, preserve)
  - **Intelligent Whisper period removal**: Removes periods before same-speaker connectors
  - Priority hierarchy: Grammatical guards → Speaker continuity → Speaker boundaries → Whisper boundaries → Semantic splitting
  - Enables comprehensive debugging with split metadata

- **Sentence Formatting** (`sentence_formatter.py`) - NEW in v0.5.0
  - **Unified `SentenceFormatter` class**: Consolidates all post-processing merge operations
  - Handles domain, decimal, appositive, and emphatic word merges in one location
  - **Speaker-aware merge decisions**: NEVER merges different speakers (prevents cross-speaker bugs)
  - Merge provenance tracking with `MergeMetadata` dataclass
  - Natural language guards prevent false domain merges (e.g., "jugar. Es que..." stays separate)
  - 100% backward compatible when speaker data not available (non-diarization mode)
  - Debug support via `--dump-merge-metadata` flag

- **Punctuation and formatting** (`punctuation_restorer.py`)
  - `restore_punctuation(...)` → Uses `SentenceSplitter` for boundary decisions (v0.4.0+). This is the only entry point; it delegates to `_split_and_punctuate()`, which forks into a Spanish branch and a light `_format_non_spanish_text()` branch for en/fr/pt/de.
  - **Centralized punctuation system**: `_should_add_terminal_punctuation()` with context-aware processing
  - **Context types**: `STANDALONE_SEGMENT`, `SENTENCE_END`, `FRAGMENT`, `TRAILING`, `SPANISH_SPECIFIC`
  - Curated regex rules; a sentence keeps Whisper's terminal mark, one without a mark gets `.` (no question/exclamation guessing since v0.18.0, #34)
  - Language-specific formatting (ES/EN/FR/PT/DE)
  - Comma spacing normalization is centralized in `_normalize_comma_spacing(text)` and must not be duplicated inline at call sites. This helper removes spaces before commas, deduplicates multiple commas, and ensures a single space after commas. Trade-off: thousands separators like `1,000` will appear as `1, 000` to guarantee correct spacing for common number lists.
  - Comprehensive domain protection: preserves single TLDs (`github.io`, `harvard.edu`) and compound TLDs (`bbc.co.uk`, `amazon.com.br`) across all processing stages
  - Domain assembly logic: uses a general multi-pass merge loop to recover split domains across sentence boundaries and intermediate transformations
  - Spanish false domain prevention: centralized exclusion logic prevents Spanish words (e.g., `uno.de`, `este.es`, `naturales.es`) from being incorrectly treated as domains
  - Natural language domain merge guards (v0.4.4): prevents false domain merges when sentences end with words matching TLDs (e.g., "jugar." + "Es que..." should NOT merge as "jugar.es"). Only merges if sentence is short (< 50 chars) OR label is capitalized, ensuring domain detection targets actual URL mentions rather than natural language coincidences
  - Spanish processing wraps all transformations with domain masking/unmasking so that URLs (including subdomains like `www.example.com`) remain intact through punctuation and capitalization stages
  - Location appositive normalization (EN/ES/FR/DE): punctuation-restoration converts ", <preposition> <Location>. <Location>" to ", <preposition> <Location>, <Location>" using language-specific prepositions (ES: de; EN: from/in; FR: de/du/des; PT: de/do/da/dos/das/em; DE: aus/von/in). Also normalizes direct comma-separated forms like "City, Region. and/pero/y …" to keep the location intact and continue the clause. Includes a new-sentence guard to avoid merging when the following fragment starts a new sentence with a subject (e.g., "Y yo …", "And I …", "Et je …", "Und ich …").
  - TXT writer multilingual location protection: during final TXT splitting, protects appositive location patterns like ", <preposition> <Location>. <Location>" to avoid breaking location descriptions. Applies across EN/ES/FR/PT/DE using language-specific prepositions (ES: de; EN: from/in; FR: de/du/des; PT: de/do/da/dos/das/em; DE: aus/von/in); restores protected periods after splitting.
  - Spanish greeting and inverted-question guards:
    - Guard comma insertion after greetings: avoid comma after `Hola` when followed by `a`/`para` (e.g., "Hola para todos")
    - When a greeting precedes an inverted mark (`¿`/`¡`), add a comma only if absent to prevent duplicate commas
    - If a sentence begins with a greeting and contains an embedded Spanish question, do not add a leading `¿` at the start; keep only the embedded `¿ … ?`
  - Spanish appositive merge guard: only merge `..., de <Proper>. <Proper> ...` when the second fragment is just a location continuation (minimal trailing content). Prevents accidental merging when the next sentence contains additional clauses.
  - Sentence assembly public helper:
    - `assemble_sentences_from_processed(processed, language)` which performs ellipsis continuation, domain-aware splitting, and French short-connector merging
  - Cross-segment carry of trailing fragments for French and Spanish
  - SRT/VTT normalization in CLI: reading-speed-based cue timing; INFO log summarizes trimmed cues

## Configuration

- **Environment variables**
  - `HF_HOME`: Hugging Face cache root
  - `WHISPER_MODEL`: default Whisper model name (overridden by CLI `--model`)
  - `OMP_NUM_THREADS`: Whisper CPU thread count when `--cpu-threads` is absent (overridden by the flag; invalid values warned and ignored)
  - Optionally set `HF_HUB_OFFLINE=1` when caches are warm
- **Runtime flags** (CLI)
  - `--output_dir <dir>` (required)
  - `--language <code>|auto` (default auto)
  - `--output_format {txt|srt|vtt}` (default txt)
  - `--single` (disable manual chunking)
  - `--model {tiny,base,small,medium,large,large-v2,large-v3}` (default `medium`; precedence: CLI > `WHISPER_MODEL` env > default)
  - `--translate` (Whisper `task=translate`; punctuation uses English rules)
  - `--compute-type {auto,int8,int8_float16,int8_float32,float16,float32}` (default auto)
  - `--beam-size <int>` (beam size for decoding; default 3)
  - `--cpu-threads <int>` (CPU threads for Whisper/CTranslate2; must be >= 1; default auto-detect; precedence: CLI > `OMP_NUM_THREADS` env > detected cores)
  - `--no-vad` (disable VAD filtering; default is enabled)
  - `--vad-speech-pad-ms <int>` (padding in ms when VAD is enabled; default 200)
  - `--dump-raw` (also write raw Whisper output for debugging to `<basename>_raw.txt` in `--output_dir`)
  - `--enable-diarization` (enable speaker diarization for improved sentence boundaries; default disabled)
  - `--min-speakers <int>` (minimum number of speakers for diarization; default auto-detect)
  - `--max-speakers <int>` (maximum number of speakers for diarization; default auto-detect)
  - `--hf-token <str>` (Hugging Face token for pyannote model access; required for first download)
  - `--dump-diarization` (write diarization debug dump to `<basename>_diarization.txt`; requires `--enable-diarization`)
  - `--quiet`/`--verbose`/`--debug` (mutually exclusive; default verbose)
    - `--debug` shows detailed sentence splitting decisions and speaker segment tracking

## Operations

- **Modes**
  - Single-call: transcribe entire file; best context, higher resource usage
  - Chunked: default for long files; overlap + prompt tail for continuity
- **Caching**
  - Mount volumes to persist models between runs:
    - Faster-Whisper and pyannote via Hugging Face Hub: `models/huggingface/` → `/root/.cache/huggingface`
    - Media: `audio-files/` → `/app/audio-files`
  - Build efficiency:
    - Combine pip installs into a single `RUN` with `--no-cache-dir`
    - Keep `COPY . .` last to maximize layer caching
    - Use `.dockerignore` to exclude large local media and caches (`audio-files/`, `models/`)
- **Error handling**
  - Early exits for invalid input or unwritable output
  - Typed exceptions surfaced from the orchestrator and mapped to exit codes:
    - `InvalidInputError` (2), `ModelLoadError` (3), `TranscriptionError` (4), `OutputWriteError` (5), unexpected (1)
  - Logging via a single `podscripter` logger; three levels:
    - `--quiet` → ERROR (minimal)
    - `--verbose` → INFO (default; lifecycle logs)
    - `--debug` → DEBUG (detailed sentence splitting, speaker tracking, connector evaluations)

## Performance characteristics

- CPU-friendly defaults (`compute_type=auto`, modest beam size)
- Whisper CPU threads resolve as `--cpu-threads` > `OMP_NUM_THREADS` > detected logical cores, and are passed explicitly as CTranslate2 `intra_threads` at model construction — order-independent, so env-var timing does not matter. torch and OpenBLAS keep their own core-count defaults (podscripter does not set thread counts for them).
- Known limitation: thread detection uses scheduler affinity, so `docker run --cpuset-cpus` is honored but a cgroup CPU *quota* (`docker run --cpus=N`) is not — pass `--cpu-threads` explicitly when running under a quota.
- Overlap + dedupe minimizes boundary artifacts
- Prompt tail (~200 chars) improves chunk continuity

## Testing and quality gates

- **Framework**: pytest (configured in `pyproject.toml`; shared fixtures in `tests/conftest.py`)
- All tests run in Docker with caches mounted
- Language-specific and cross-language tests for punctuation, splitting, and domain protection (including compound TLD support)
- Tests are categorized via pytest markers:
  - `core`: primary language tests, bug-fix regressions, unit tests (run by default)
  - `multilingual`: cross-language aggregate tests (run by default)
  - `transcription`: integration tests requiring models/media (opt-in via `pytest -m transcription`)
- Default run (`pytest`) executes core + multilingual; transcription tests are excluded unless explicitly requested
- 37 test invocations across 6 files are marked `@pytest.mark.xfail` (per-parameter on parametrized tests). These are all verified limitations: 35 for sentence splitting/formatting on unpunctuated input and 2 for inverted question-mark fusion cleanup. The 50 implicit/verb-first question-detection xfails were retired in v0.10.1 when that issue was closed as an accepted limitation (production relies on Whisper's native punctuation; text-only detection of verb-first questions is inherently ambiguous). Low-value xfail tests (run-on detection, initials, numbers, whisper boundaries) were removed in v0.8.2. The remaining text-only question-detection tests were retired or rewritten for Whisper-punctuated input in v0.18.0, when the sentence-similarity model was removed (#34). See AGENTS.md for root causes and rationale.

### Real-audio EN/ES/FR test corpus (three tiers)

- **Tier 1 — regression** (`tests/test_audio_fixtures.py`, `@pytest.mark.transcription`): per-clip `.expected.json` metadata under `tests/fixtures/audio/<lang>/` (currently `en/`, `es/`, `fr/`) paired with audio hosted in the public HuggingFace dataset `podscripter-project/test-fixtures`, pinned to a specific commit revision in `tests/fixtures/audio/download.py`. Each fixture runs through the full pipeline (`audio -> Whisper -> pyannote -> SentenceSplitter -> SentenceFormatter -> writer`) with the same flags as typical manual usage (`enable_diarization=True`, `model_name="medium"`, `beam_size=3`, `single_call=True`). Long fixtures (with `"modes": ["single", "chunked"]`) also exercise `_split_audio_with_overlap` / `_dedupe_segments` / `_accumulate_segments`. Asserted thresholds: WER (via `jiwer`) and DER (via `pyannote.metrics`) with per-fixture loose bounds that absorb pyannote/Whisper non-determinism. Spanish fixtures additionally exercise the `spanish-questions` pattern (requires both `¿` and `?` in output). All three primary languages have one long multi-speaker MLS-concat fixture exercising both `single` and `chunked` modes (`en/librispeech_two_speakers_long.flac`, `es/mls_es_two_speakers_long.flac`, `fr/mls_fr_two_speakers_long.flac`).
- **Tier 2 — quality benchmark** (`tests/benchmarks/`): runs the pipeline over bounded public dataset subsets and tracks **WER** per clip against a committed, populated `tests/benchmarks/baseline.json` (75 clips: 15 each of FLEURS en_us/es_419/fr_fr + MLS Spanish/French, `medium` model). FLEURS is pulled as its per-language test archive; MLS is *streamed* clip-by-clip from `facebook/multilingual_librispeech` (raw `.opus` + `transcripts.tsv`, bounded by `--mls-max-items`) rather than downloaded as the multi-GB monolithic archive. WER-only by design — every Tier 2 dataset is single-speaker, so DER is left to the Tier 1 multi-speaker fixtures (`compare_baseline.py` will still diff a `der` field if one is added later). The baseline was populated by running the benchmark twice on a clean image and confirming bit-identical per-clip WER (decoding is deterministic), then committing the second run. **Not run per-PR and not in CI** — it is a manual, ad-hoc drift gate run deliberately after a transcription/model change; refresh `baseline.json` in the same change when intentionally accepting drift. Optional future axes (DER + multi-speaker `chunked` mode, VoxPopuli/LibriSpeech enumeration, nightly CI) are deferred — see the `Tier 2 benchmark — remaining optional axes` entry in `AGENTS.md` §6.
- **Tier 3 — bug fixtures**: trimmed clips of real failures live in the same HF dataset under `<lang>/bug_<name>.<ext>`, paired with focused regression tests mirroring `tests/test_episodio272_speaker_split_exclamation.py`. The `HF_REVISION` bump lands in the same PR as the metadata + test so the audio and tests stay in lockstep across `git checkout`s.
- **Storage approach**: the podscripter repo stays binary-free (matches the existing `.gitignore` policy for `audio-files/` and `models/`); audio fixtures live exclusively in the HF dataset and are downloaded into the same `HF_HOME` cache as Whisper + pyannote models. License compliance (CC-BY 4.0 / CC0 only) is enforced by `tests/fixtures/audio/_validate_licensing.py`, which runs on every `pytest` invocation under the default `core` marker.

## Extensibility

- Add languages via `LanguageConfig` (built by `_get_language_config(language)`) and per-language helpers. Thresholds come from `_get_language_thresholds(language)`, a base dict plus per-language overrides.
- Word sets keyed by language (`COMPARATIVE_PARTICLES`, `INFINITIVE_GOVERNING_VERBS`, the forbidden-sentence-final sets, …) take a new key. Since v0.13.0 that includes the three splitter word pools: add a key to `CONNECTOR_WORDS_BY_LANG`, `COORDINATING_CONJUNCTIONS_BY_LANG` and `CONTINUATIVE_AUXILIARY_VERBS_BY_LANG` in `sentence_splitter.py`; `__init__` resolves them onto `self.*` and every read site already uses `self.`. They were a single shared es/en/fr/de pool until v0.13.0, which is why Portuguese had to be special-cased onto the instance — that workaround is gone. A language with no key gets empty pools (since v0.14.0; it previously got the mixed-language union, which forbade valid Italian endings like `era`/`ora`).
- `QUOTED_TEACHING_LANGUAGE_WORDS` additionally forbids ending a sentence on a function word of the language being *taught* — language-learning podcasts quote the target language as vocabulary ("Esa palabra, so, tiene más de diez traducciones"). Add a key for a new language if its speakers commonly teach another.
- Tune thresholds centrally without rewriting logic
- Additional output formats can be added in the writer layer

## Known limitations

- Only the languages in `language_support.TAILORED_LANGUAGES` (EN/ES/FR/PT, plus DE, experimental since v0.8.7) get language-specific processing. Every other Whisper language runs in generic mode (v0.14.0): the output is Whisper's own text in sentences and paragraphs, with no question detection, domain rejoining, grammatical split guards or capitalization. `language_support.is_tailored()` is the single predicate, backed by a static list since v0.15.0.
- Portuguese uses the light formatting path shared with EN/FR/DE, so it inherits that path's limitations: the location-comma heuristic needs capitalized place names and nothing capitalizes lowercase input (so "de lisboa portugal" gets no comma, exactly as EN "from london england" does), and question detection matches on the first token only (so "a que horas …" is missed). Portuguese does NOT get the Spanish inverted `¿`/`¡` handling, which is correct — Portuguese has no opening marks.
- No proper-noun capitalization: names and places keep Whisper's casing. spaCy capitalization was removed in v0.15.0; its output had not reached the transcript since v0.4.0.
- Perfect punctuation restoration is not guaranteed; favors robust heuristics
- Thousands separators include a space after commas (e.g., `1, 000`) due to centralized comma spacing. This trade-off was chosen to reliably fix number-list spacing in transcripts.
- Person initials (e.g., "C. S. Lewis" → "C.S. Lewis") are normalized by `_normalize_initials_and_acronyms()` in `_assemble_sentences()`, before `restore_punctuation()`; calling `restore_punctuation()` directly skips that step.

## Recent architectural improvements

### Unified Sentence Splitting (2025 - v0.4.0)
- **Problem solved**: Sentence splitting logic was scattered across 5+ locations in the codebase, making debugging and maintenance extremely difficult. The period-before-same-speaker-connector bug couldn't be solved without architectural change.
- **Solution**: Created unified `SentenceSplitter` class in `sentence_splitter.py` that consolidates ALL splitting logic
- **Benefits**:
  - Single source of truth for all sentence boundary decisions
  - Tracks punctuation provenance (Whisper vs our logic)
  - Coordinates speaker context with punctuation decisions
  - Intelligently removes Whisper periods before same-speaker connectors
  - Enables comprehensive debugging with split metadata
  - Future splitting features only require changes to one class
- **Implementation**: `SentenceSplitter` class with priority hierarchy: Grammatical guards → Speaker continuity → Speaker boundaries → Whisper boundaries → Semantic splitting
- **Impact**: Solved the period-before-same-speaker-connector bug across all languages (ES/EN/FR/PT/DE)

### Unified Sentence Formatting (2025 - v0.5.0)
- **Problem solved**: Post-processing merge operations were scattered across `podscripter.py` with no coordination with speaker boundaries, causing cross-speaker merge bugs (e.g., "jugar. Es que..." incorrectly merging as "jugar.es" across different speakers).
- **Solution**: Created unified `SentenceFormatter` class in `sentence_formatter.py` that consolidates ALL post-processing merges
- **Benefits**:
  - Single source of truth for all merge operations (domain, decimal, appositive, emphatic)
  - Speaker-aware merge decisions: NEVER merges different speakers
  - Merge provenance tracking for debugging
  - Natural language guards prevent false domain merges
  - 100% backward compatible for non-diarization mode
  - Future merge patterns only require extending `SentenceFormatter`
- **Implementation**: `SentenceFormatter` class with speaker boundary checks before every merge operation
- **Impact**: Solved cross-speaker merge bugs across all merge types; improved debuggability with `--dump-merge-metadata` flag

### Centralized Punctuation System (2025 - v0.3.0)
- **Problem solved**: Previously, period insertion logic was scattered across 14+ locations in the codebase, making bugs like "Ve a" → "Ve a." difficult to fix and maintain
- **Solution**: Centralized all punctuation decisions into `_should_add_terminal_punctuation()` with context-aware processing
- **Benefits**: 
  - Single source of truth for punctuation logic
  - Context-aware processing prevents incomplete phrase punctuation
  - Easier debugging and maintenance
  - Prevents similar bugs in the future
- **Implementation**: Uses `PunctuationContext` enum to apply different rules for different scenarios (Whisper segments vs complete sentences)

### Whisper segment boundary integration

- The orchestrator now passes `all_segments` into sentence assembly. `_assemble_sentences(all_text, all_segments, ...)` extracts Whisper segment end positions and forwards them to `restore_punctuation(text, language, whisper_segments=...)`.
- `restore_punctuation` -> `_split_and_punctuate` (both in `punctuation_restorer.py`) instantiates `SentenceSplitter` (`sentence_splitter.py`), which converts character boundaries to word indices and uses them as prioritized hints inside `SentenceSplitter.split(...)` and `SentenceSplitter._should_end_sentence_here(...)`. (The former module-level `_semantic_split_into_sentences()` / `_should_end_sentence_here()` in `punctuation_restorer.py` were removed once `SentenceSplitter` became the sole splitting path; see CHANGELOG 0.10.2.)
- Hints are gated by grammatical rules and minimum chunk size; they are ignored for invalid break positions (e.g., conjunctions/prepositions/continuative verbs).
- Thresholds (language-agnostic; in `_get_language_thresholds(language)`):
  - `min_words_whisper_break` (default 10)
  - `max_words_force_split` (default 100)
  - `semantic_whisper_lookahead` (default 8): before a PRIORITY-5 split fires, scan the next N words for a Whisper boundary; if one exists, defer the split so the higher-priority boundary is evaluated at its natural position
  - `semantic_lookback_min_words` (default 10): when a semantic split fires, end the sentence at the latest Whisper sentence end in the chunk instead, if at least N words precede it
- Backward compatible: behavior is unchanged when boundaries are not provided.

Tests: `tests/test_whisper_boundary_integration.py` covers extraction, gating, and multi-language behavior.

### Speaker Diarization Integration (2025)

Podscripter optionally uses speaker diarization to detect when speakers change, providing high-priority hints for sentence boundaries.

**Library**: pyannote.audio 4.0.4 (community-1 pipeline)

**Language**: diarization is purely acoustic (segmentation + speaker embeddings + clustering; the pipeline config has no language key), so it runs the same for every language, tailored or generic.

**Integration**: Full speaker segment information (with labels and ranges) is threaded through the entire punctuation pipeline to enable speaker-aware sentence splitting.

**Speaker Segment Tracking** (v0.3.1, enhanced in v0.4.2, v0.5.2, v0.6.0):
- **Full speaker context**: Instead of just boundary timestamps, entire speaker segments (with labels and ranges) are tracked
- **Conversion pipeline**:
  1. `_convert_speaker_segments_to_char_ranges()`: Time-based segments → character positions in text
     - **v0.4.2**: Used overlap-based assignment algorithm (assigned each Whisper segment to ONE speaker with most overlap)
     - **v0.5.2**: SPLITS Whisper segments when they contain multiple speakers instead of assigning to single speaker
       - Detects all overlapping speakers per Whisper segment
       - Splits segments proportionally based on time overlaps
       - Attempts to split at word boundaries for cleaner results
       - Merges consecutive ranges from the same speaker
       - **v0.5.2.1**: Filters on overlap duration (not total duration) to preserve short utterances
       - **v0.5.2.2**: Applies dominant speaker threshold (>80%) to filter edge misattributions
       - **v0.5.2.3**: Refined threshold to only apply at segment edges (first/last 10%), preserving middle utterances
       - **v0.17.0**: Speaker segments < 1.3s are dropped unless Whisper-corroborated (cover >= 40% of a Whisper segment that is not a continuation); a corroborated one claims that Whisper segment wholly (#7)
     - **v0.17.1**: No more splits inside a Whisper segment: each goes wholly to the speaker with the most total overlap (the v0.4.2 rule, now after the 1.3s filter). In 47 hand-labeled mid-segment splits (six Spanish episodes), the turn change was always at a Whisper segment edge or absent, and the proportional split cut phrases and words into fragments (#6). Supersedes the v0.5.2 split and its v0.5.2.2/v0.5.2.3 edge thresholds
  2. `_convert_char_ranges_to_word_ranges()`: Character positions → word indices
  3. `_get_speaker_at_word()`: Query speaker label at any word position
- **Connector word handling**: When a sentence would start with a connector word ("Y", "O", "and", "et", "und"), check if the same speaker is continuing. If yes, merge into previous sentence. If no (different speaker), allow the break. A connector that opens its own question or exclamation ("¿Y") never merges (v0.19.2, #25).
- **Example**: `"...Colombia. Y yo soy..."` stays together if same speaker, splits if different speaker starting with "Y"
- **v0.6.0 Speaker-Aware Output**:
  - **Utterance and Sentence dataclasses**: Speaker information flows through entire pipeline
    - `Utterance`: Represents a single speaker's contribution (text, speaker, word range)
    - `Sentence`: Contains text, list of utterances, and primary speaker
  - **Speaker tracking in pipeline**:
    - `SentenceSplitter._detect_speaker_changes_in_sentence()`: Splits sentences into utterances based on speaker segments
    - `SentenceFormatter`: Preserves utterances when merging sentences
    - `_write_txt()`: Adds extra paragraph break (`\n\n\n`) when speaker changes between sentences
  - **Impact**: Visual separation of different speakers in output while preserving same-speaker grouping

**Priority hierarchy** (in `SentenceSplitter._should_end_sentence_here`, `sentence_splitter.py`):
1. **Speaker boundaries** (HIGHEST priority - min 1 word, v0.6.1)
   - **v0.4.2**: `SentenceSplitter` only extracts boundaries where speaker changes (not from all segments)
   - **v0.4.3**: Speaker boundaries ALWAYS create splits, even if next word is a connector (different speakers must be separated)
   - **v0.6.1**: Removed connector word checks that were incorrectly blocking speaker splits; reduced threshold from 4 to 1 word
   - **v0.8.6**: Spanish inverted `¡...!`/`¿...?` protection — `_convert_segments_to_word_boundaries()` calls `_shift_boundary_past_unclosed_mark()` which moves any speaker boundary that lands inside an unclosed Spanish inverted exclamation/question forward to the word containing the closing mark (25-word lookahead). The split still happens (the v0.4.3 guarantee is preserved), but it lands after the construct is balanced. Prevents bugs like `"Así que, ¡empecemos, Nate!"` being broken into `"Así que, ¡empecemos."` and `" Nate! ..."` when diarization places a speaker change between `"empecemos,"` and `"Nate!"`
2. Grammatical guards (never break on conjunctions/prepositions/auxiliary verbs)
   - **v0.6.3**: Expanded `CONTINUATIVE_AUXILIARY_VERBS` to include infinitives (`ser`, `estar`, `be`, `have`, `être`, `avoir`, `sein`, `haben`, etc.) and preterite forms (`fue`, `fueron`, `was`, `were`, `fut`, `furent`, `wurde`, etc.)
   - **v0.6.3**: Added guard for numbers followed by time/measurement units (prevents "a los 18. Años" → keeps "a los 18 años")
   - **v0.6.3**: Added `_is_past_participle()` helper and guard to prevent splitting auxiliary verbs from past participles (prevents "fueron. Dirigidos" → keeps "fueron dirigidos")
   - **v0.10.7**: Extended the Spanish `spanish_forbidden` set in `_violates_grammatical_rules()` with words that can *never* end a sentence: proclitic object/reflexive pronouns (`me`, `te`, `se`, `nos`, `os`, `le`, `les`, `lo` — attach forward to the verb, prevents "me. Imagino") and apocopated prenominal adjectives (`buen`, `gran`, `primer`, `tercer`, `algún`, `san` — exist only before a noun, prevents "un buen. Apartamento"). `mal` deliberately excluded (also an adverb that can end a sentence: "me trata mal").
3. Whisper boundaries (medium priority - min 10 words)
   - **Whisper boundary skipping**: If a speaker boundary is within the next 3 words AND next word is connector/lowercase, skip the Whisper boundary to avoid splitting when the same speaker continues across Whisper segments
   - **v0.4.2**: Periods at skipped boundaries are now automatically removed
   - **v0.4.3**: Reduced lookahead window from 15 words to 3 words, added continuation checks to prevent over-aggressive skipping
   - **v0.6.2**: Spanish inverted question/exclamation protection - before allowing splits at Whisper boundaries, check if inside unclosed `¿...?` or `¡...!` via `_is_inside_unclosed_question()` helper
   - **v0.17.2**: `_drop_continuation_boundaries()` removes a Whisper boundary when its word has no terminal or clause punctuation and the next word starts lowercase (#29), so neither this check nor the semantic lookahead treats it as a sentence end
4. General min_chunk_before_split check (20 words for Spanish, 15 for others)
5. Length-based fallback ("semantic" split): fires once the chunk reaches `min_chunk_semantic_break` and the guards below allow it. Until v0.18.0 a sentence-similarity check also had to agree; it said yes at real sentence ends and mid-phrase alike (AUC 0.53), so it was removed (#34). The `semantic_*` names stay.
   - **v0.7.1**: Whisper boundary lookahead — before splitting, scan the next `semantic_whisper_lookahead` words (default 8) for a Whisper boundary; if found, defer the split so the higher-priority Whisper boundary (PRIORITY 3) is evaluated at its natural position. Prevents a split a few words before a real sentence boundary.
   - **v0.10.7**: Grammatical guards on the *semantic split point* — before splitting, suppress splits that would sever tightly-bound constructions on a long single-speaker run (where no Whisper/speaker boundary exists). These are scoped to the semantic path (unlike PRIORITY 2, which is language-general never-break) because each construction *can* legitimately sit at a sentence edge in other contexts: comparative particles both edges (`un poco | más | baratos`, es/en/fr/de — `_is_bound_comparative_break()`), the clause-hinge `que` both edges (`imagino | que | puedes` — `SEMANTIC_BREAK_HINGE_WORDS`), modal + governed infinitive (`puedes | encontrar` — `_is_modal_infinitive_break()`), and infinitive + complement (`encontrar | un buen apartamento` — `_is_infinitive_complement_break()`). Conditional guards fire only when the following word is lowercase (a genuinely sentence-final token is followed by a capitalized word). Discovered peeling one long run-on sentence in `Episodio300.mp3`.
   - **v0.17.3**: Look-back to a Whisper sentence end (#32) — the split itself only says "this chunk is long". The chunk often spans sentence ends Whisper wrote (periods inside a segment, or removed before a same-speaker connector), so `_evaluate_boundaries()` ends the sentence at the latest one (`. ? ! …` + capital, `semantic_lookback_min_words` in; `_semantic_lookback_index()`) and carries the rest into the next chunk. A removed connector period is restored and exempt from the `_process_whisper_punctuation()` merge. No such sentence end → split where it fired, which keeps unpunctuated input bounded. Commas are deliberately not candidates.

**Critical implementation details**: 
- Speaker/Whisper boundary checks happen BEFORE the general `min_chunk_before_split` threshold check to ensure short phrases like "Mateo 712" can break at speaker changes
- Whisper boundaries are skipped only when a speaker boundary is very close (3 words) AND next word suggests continuation (connector or lowercase)
- **v0.4.2**: Whisper-added periods at skipped boundaries are now tracked and removed automatically
- **v0.4.3**: Speaker boundaries are never skipped, ensuring different speakers are always separated even with connector words
- **v0.6.1**: Period removal before connectors only happens when SAME speaker continues (verified via `_get_speaker_at_word()`); `end_word` in speaker segments is treated as EXCLUSIVE (like Python slices)
- **v0.6.2**: Spanish unclosed inverted question/exclamation protection prevents splits inside `¿...?` and `¡...!` constructs at Whisper boundaries
- **v0.8.6**: Spanish unclosed inverted question/exclamation protection extended to speaker boundaries via `_shift_boundary_past_unclosed_mark()`. Instead of deferring the split (as the v0.6.2 Whisper-boundary protection does), speaker boundaries that fall inside an unclosed `¡...!`/`¿...?` are shifted forward to the word containing the closing mark, so the speaker change still produces a sentence break — just at a grammatically valid position.

**Opt-in**: Disabled by default, enabled via `--enable-diarization` flag.

Benefits:
- More accurate sentence breaks at dialogue transitions
- Especially useful for interviews, conversations, and multi-speaker content
- Complements the Whisper boundaries and grammatical guards
- Natural speaker changes almost always align with sentence boundaries

Caching:
- Models cached under `HF_HOME` (`/root/.cache/huggingface`, mounted from `models/huggingface`)
- Requires Hugging Face token for first-time model download (`--hf-token` or `HF_TOKEN` env var)
- Subsequent runs use cached models for fast startup

Threading through pipeline:
- Diarization runs on media file before transcription (can be parallelized in future)
- Speaker boundaries extracted via `_extract_speaker_boundaries(...)` as timestamps (seconds)
- Timestamps converted to character positions via `_convert_speaker_timestamps_to_char_positions(...)` in `_assemble_sentences(...)`
- Passed SEPARATELY to `restore_punctuation(..., whisper_boundaries=..., speaker_boundaries=...)`
- Converted to word indices in `_split_and_punctuate()`
- Full speaker segments converted to word ranges and passed as `speaker_word_segments` parameter
- Checked with low threshold (1 word, v0.6.1) in `SentenceSplitter._should_end_sentence_here(..., speaker_word_boundaries=..., speaker_word_segments=...)`
- Used for connector word continuity checks: "Is the same speaker continuing with 'Y'?"

Configuration:
- `DEFAULT_DIARIZATION_DEVICE = "cpu"` (can use GPU if available)
- `SPEAKER_BOUNDARY_EPSILON_SEC = 1.0` (merge boundaries within 1s)
- `MIN_SPEAKER_SEGMENT_SEC = 0.5` (v0.4.2: lowered from 2.0s to capture brief speaker changes while filtering noise)

Debugging:
- Use `--dump-diarization` to write `<basename>_diarization.txt` with:
  - Summary (speaker count, segment count, filtering parameters)
  - Raw speaker segments from pyannote (timestamps and speaker labels)
  - Speaker boundary analysis (each change with included/filtered status and reason)
  - Final speaker boundaries used for sentence splitting
  - Whisper segment boundaries (for comparison)
  - Merged boundaries with source labels (speaker/whisper)
- Helps troubleshoot why specific speaker changes did not cause sentence breaks

**Sentence Re-splitting Protection** (v0.3.1):
- **Problem**: Sentence splitting was happening in three separate places, causing speaker-aware boundaries to be overridden
- **Solution**: When speaker segments are used:
  1. `restore_punctuation()` returns tuple `(text, sentences_list)` with pre-split sentences
  2. Spanish post-processing bypasses `_split_sentences_preserving_delims()` and returns pre-split list
  3. `podscripter.py` uses pre-split sentences, skipping `assemble_sentences_from_processed()`
  4. `_write_txt()` accepts `skip_resplit=True` to write sentences without final splitting
- **Result**: Speaker-aware sentence boundaries are preserved through entire pipeline to file output

## Key files

- `podscripter.py`: orchestration, chunking, ASR, output
- `sentence_splitter.py`: unified sentence splitting with punctuation provenance tracking (v0.4.0+)
- `sentence_formatter.py`: unified post-processing merge operations with speaker-aware decisions (v0.5.0+)
- `punctuation_restorer.py`: punctuation restoration, language formatting, capitalization
- `domain_utils.py`: centralized domain detection, masking, and Spanish false domain prevention
- `language_support.py`: which languages are tailored vs generic (`is_tailored()`, a static list); Whisper language-code validation
- `speaker_diarization.py`: speaker change detection and boundary extraction (optional feature)
- `Dockerfile`: runtime and dependency setup
