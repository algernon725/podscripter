#!/usr/bin/env python3
"""
MIT License

Copyright (c) 2025 Algernon Greenidge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

"""
Transcribe audio files into sentences and save as TXT, SRT or VTT files.
Primary language focus: English (en), Spanish (es), French (fr), Portuguese (pt).
German (de) is experimental. Any other Whisper language is transcribed in
generic mode: Whisper's own punctuation and capitalization are preserved, with no
language-specific processing (see language_support.py).
"""

import re
import sys
import os
import time
import argparse
import difflib
import logging
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, TYPE_CHECKING, cast

if TYPE_CHECKING:
    # Imported only for typing; speaker_diarization pulls heavy deps, so it is
    # otherwise imported lazily inside functions.
    from speaker_diarization import DiarizationResult

from pydub import AudioSegment
import ctranslate2
from faster_whisper import WhisperModel
from tempfile import TemporaryDirectory, NamedTemporaryFile

from punctuation_restorer import (
    restore_punctuation,
)
from domain_utils import (
    fix_spaced_domains,
    mask_domains,
    unmask_domains,
    SINGLE_MASK,
    UPPER_ACCENTED,
    LOWER_ACCENTED,
)
from sentence_splitter import Sentence, Utterance
from language_support import is_tailored, is_whisper_language

# Messaging only: which tailored languages are "primary" vs "experimental" (de).
# Behavior is driven by language_support.is_tailored(), the single notion of
# "supported" since v0.14.0 -- this set, get_supported_languages() and the
# scattered per-language literals used to disagree.
FOCUS_LANGS = {"en", "es", "fr", "pt"}

# Function words the punctuation restorer sometimes over-capitalizes mid-sentence,
# per language. Used by the TXT writer's _fix_mid_sentence_capitals().
#
# A language with no entry here gets an empty list, i.e. the pass is a no-op.
# Until v0.13.0 it fell back to the Spanish list instead, which corrupted English:
# Spanish "U" (= "or" before o-) lowercased the acronym in "the U.S. Capitol",
# which came out as "the u. S. Capitol".
#
# Keep these lists conservative. Only add a word that is never legitimately
# capitalized mid-sentence in that language. Single letters are excluded on
# purpose everywhere: "Plan A", "Section B", "Vitamin D" and acronym initials are
# all valid. German is deliberately the shortest list, since German capitalizes
# every noun.
_MID_SENTENCE_LOWERCASE_WORDS: dict[str, tuple[str, ...]] = {
    'es': (
        'Y', 'E', 'O', 'U', 'A', 'De', 'En', 'Por', 'Para', 'Con', 'Sin',
        'Sobre', 'Entre', 'Pero', 'Ni', 'Mas', 'Sino', 'Desde', 'Hasta', 'Hacia',
        'La', 'El', 'Los', 'Las', 'Un', 'Una', 'Unos', 'Unas',
        'Aquí', 'Ahí', 'Allí', 'También', 'Todo', 'Todos', 'Toda', 'Todas',
    ),
    'pt': (
        'E', 'Ou', 'Mas', 'Nem', 'A', 'O', 'As', 'Os', 'De', 'Do', 'Da',
        'Dos', 'Das', 'Em', 'No', 'Na', 'Nos', 'Nas', 'Ao', 'À', 'Aos', 'Às',
        'Pelo', 'Pela', 'Por', 'Para', 'Com', 'Sem', 'Sobre', 'Entre',
        'Até', 'Desde', 'Um', 'Uma', 'Uns', 'Umas',
        'Aqui', 'Ali', 'Lá', 'Também', 'Todo', 'Todos', 'Toda', 'Todas',
    ),
    'en': (
        'And', 'But', 'Or', 'Nor', 'Yet',
    ),
    'fr': (
        'Et', 'Ou', 'Mais', 'Donc', 'Ni', 'Car',
    ),
    'de': (
        'Und', 'Oder', 'Aber', 'Denn', 'Sondern',
    ),
}

# Languages whose dotted abbreviations the TXT writer keeps compact ("a.m.",
# "e.g.", "Ph.D.", "U.S.", "C.S. Lewis"). Everywhere else the writer's
# space-after-period safety net spaces them ("EE. UU.", "a. m.", "z. B.",
# "C. S. Lewis"), which is the standard style in Spanish, German, French and
# Portuguese (#20). A run of 1-2 letter pieces each ending in a dot; the
# lookbehind keeps it from matching the tail of a longer word ("uno.de.").
_COMPACT_ABBREVIATION_LANGUAGES = frozenset({'en'})
_DOTTED_ABBREVIATION_RE = re.compile(r'(?<![\w.])(?:[A-Za-z]{1,2}\.){2,}')

DEFAULT_CHUNK_SEC = 480
DEFAULT_OVERLAP_SEC = 3
DEFAULT_BEAM_SIZE = 3
DEFAULT_COMPUTE_TYPE = "auto"
# What "auto" means on a GPU. faster-whisper itself would pick int8_float16, but on an AMD
# R9700 float16 was about 10% faster, gave the same text when repeated, and stayed closest
# to the uncompressed model.
GPU_COMPUTE_TYPE = "float16"
DEFAULT_DEVICE = "cpu"
DEFAULT_MODEL_NAME = "medium"

def _whisper_display_name(model_name: str) -> str:
    return f"openai/whisper-{model_name}"

DEDUPE_EPSILON_SEC = 0.05
PROMPT_TAIL_CHARS = 200
# Repeats in a row -> letters they must add up to. In test episodes, real speech had at most 10
# letters in four or more repeats ("no" five times) and 36 in three ("alojamientos"). Whisper's
# loops had 66 or more, and 72 or more in three.
LOOP_MIN_LETTERS = {3: 60, 4: 30}
# About 200 characters. That kept the punctuation in 15 test windows; no previous text lost some.
RETRY_PROMPT_TOKENS = 60
# Share of the letters. Checked on 61 redone windows with known text: every one it accepted was right.
RETRY_MIN_SAME_WORDS = 0.9
# Marks per 100 letters. Normal speech has 3 to 5; when Whisper drops punctuation, close to 0.
MIN_PUNCTUATION = 1.0
DEFAULT_VAD_FILTER = True
# Below faster-whisper's default of 400 on purpose. 400 was in effect first, and was lowered
# in 2025-08 right after a "first words drop" fix. Over 11 full episodes, 400 also lost more
# words and punctuation than 200 (#38), so compare full episodes before changing this.
DEFAULT_VAD_SPEECH_PAD_MS = 200

# A speaker segment shorter than _convert_speaker_segments_to_char_ranges()'s
# 1.3 s minimum is kept when it holds at least this share of one Whisper segment's
# duration: Whisper segmented the reply on its own ("Sí.", "Noviembre.") (#7).
# Chosen precision-first from 106 hand-labeled short segments (six Spanish
# episodes): 0.40 kept 38 genuine replies and 1 artifact; 0.30 kept 45 and 6.
SHORT_SEGMENT_MIN_WHISPER_COVERAGE = 0.40

# Common valid Whisper model names for validation
ALLOWED_MODEL_NAMES = [
    "tiny",
    "base",
    "small",
    "medium",
    "large",
    "large-v2",
    "large-v3",
]

# Output formats: punctuated sentences (txt) or subtitle cues (srt, vtt)
OUTPUT_FORMATS = ("txt", "srt", "vtt")
SUBTITLE_FORMATS = ("srt", "vtt")

logger = logging.getLogger("podscripter")

class InvalidInputError(Exception):
    pass

class ModelLoadError(Exception):
    pass

class TranscriptionError(Exception):
    pass

class OutputWriteError(Exception):
    pass

class SegmentDict(TypedDict):
    start: float
    end: float
    text: str

class TranscriptionResult(TypedDict):
    segments: list[SegmentDict]
    sentences: list[Sentence]
    detected_language: str | None
    output_path: str | None
    num_segments: int
    elapsed_secs: float
    # Diarization debugging info (None if diarization not enabled)
    diarization_result: "DiarizationResult | None"
    # Whisper/merged boundaries are character positions in the assembled text (ints)
    whisper_boundaries: list[int] | None
    merged_boundaries: list[int] | None

__all__ = [
    "transcribe",
    "get_supported_languages",
    "validate_language_code",
    "TranscriptionResult",
    "SegmentDict",
]

def get_supported_languages() -> dict[str, str]:
    """Display names for common language codes.

    Not the set that gets language-specific processing -- that is
    `language_support.tailored_languages()`. Any Whisper language code is accepted.
    """
    return {
        'en': 'English','es': 'Spanish','fr': 'French','de': 'German','ja': 'Japanese','ru': 'Russian','cs': 'Czech',
        'it': 'Italian','pt': 'Portuguese','nl': 'Dutch','pl': 'Polish','tr': 'Turkish','ar': 'Arabic','zh': 'Chinese',
        'ko': 'Korean','hi': 'Hindi','sv': 'Swedish','da': 'Danish','no': 'Norwegian','fi': 'Finnish'
    }

def validate_language_code(language_code: str | None) -> str | None:
    """Return `language_code` if Whisper accepts it; None means auto-detect.

    Raises:
        InvalidInputError: the code is not a Whisper language. Raised up front so
            a typo fails in under a second instead of after loading the model.
    """
    if language_code is None:
        return None
    if not is_whisper_language(language_code):
        raise InvalidInputError(
            f"Unknown language code '{language_code}'. Use a Whisper language code "
            f"(e.g. {', '.join(sorted(FOCUS_LANGS))}) or 'auto'."
        )
    return language_code

def _language_mode_label(language: str) -> str:
    """Banner suffix describing how `language` is processed."""
    if not is_tailored(language):
        return " (generic — no language-specific processing)"
    if language not in FOCUS_LANGS:
        return " (experimental)"
    return ""

def _log_generic_language_notice(language: str) -> None:
    logger.info(
        f"Language '{language}' has no language-specific processing: Whisper's own "
        "punctuation and capitalization are preserved as-is."
    )

def _detect_cpu_count() -> int:
    """
    Logical CPUs usable by this process, floored at 1.

    Prefers scheduler affinity (honors `taskset` and `docker run --cpuset-cpus`);
    falls back to `os.cpu_count()` where `sched_getaffinity` is unavailable.
    A cgroup CPU *quota* (`docker run --cpus=N`) is not visible to either call
    and is therefore not honored.
    """
    getaffinity = getattr(os, "sched_getaffinity", None)
    if getaffinity is not None:
        try:
            return max(1, len(getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)

def _resolve_cpu_threads(cli_value: int | None) -> int:
    """
    Resolve the CPU thread count for Whisper (CTranslate2 `intra_threads`).

    Precedence: `cli_value` > `OMP_NUM_THREADS` > detected logical cores.
    An invalid `OMP_NUM_THREADS` is warned about and ignored, mirroring the
    `WHISPER_MODEL` handling in `main()`. Always returns >= 1.
    """
    if cli_value is not None:
        return max(1, cli_value)
    env_value = (os.environ.get("OMP_NUM_THREADS") or "").strip()
    if env_value:
        try:
            parsed = int(env_value)
        except ValueError:
            parsed = 0
        if parsed >= 1:
            return parsed
        logger.warning(
            f"Ignoring invalid OMP_NUM_THREADS='{env_value}'. "
            "Expected a positive integer; using the detected CPU count."
        )
    return _detect_cpu_count()

def _whisper_gpu_available() -> bool:
    """Whether Whisper's engine (CTranslate2) can use a GPU; a CPU-only build says no."""
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False

def _detect_gpu() -> str | None:
    """
    Name and memory of the GPU, e.g. "AMD Radeon AI PRO R9700, 32 GB"; None without one.

    Asks PyTorch, which is already installed for speaker diarization. Importing it takes a
    moment, so call this only when a GPU was requested.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        gpu = torch.cuda.get_device_properties(0)
        return f"{gpu.name}, {round(gpu.total_memory / 2**30)} GB"
    except Exception:
        return None

def _gpu_status(whisper_device: str, diarization_device: str | None, requested: bool) -> str:
    """
    The banner's GPU line: whether this run uses a GPU, for which steps, and which GPU.

    Args:
        whisper_device: Device Whisper will really use.
        diarization_device: Device requested for diarization; None when it is not enabled.
        requested: Whether the GPU was asked for, so that not getting one can be reported.
    """
    if not requested:
        return "disabled"
    gpu = _detect_gpu()
    steps = []
    if whisper_device == "cuda":
        steps.append("transcription")
    if diarization_device == "cuda" and gpu:
        steps.append("speaker diarization")
    if not steps:
        return "disabled (no usable GPU found)"
    return f"enabled for {' and '.join(steps)} ({gpu or 'unknown GPU'})"

def _positive_int(value: str) -> int:
    """argparse type: accept only integers >= 1."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}")
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed

def transcribe(
    media_file: str,
    *,
    output_format: str = "txt",
    language: str | None = None,
    single_call: bool = False,
    translate_to_english: bool = False,
    model: WhisperModel | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    beam_size: int = DEFAULT_BEAM_SIZE,
    cpu_threads: int | None = None,
    overlap_sec: int = DEFAULT_OVERLAP_SEC,
    quiet: bool = False,
    vad_filter: bool = DEFAULT_VAD_FILTER,
    vad_speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS,
    write_output: bool = True,
    output_dir: str | Path | None = None,
    enable_diarization: bool = False,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    hf_token: str | None = None,
    diarization_device: str | None = None,
    dump_merge_metadata: bool = False,
) -> TranscriptionResult:
    """
    Transcribe an audio/video file and optionally write the result to disk.

    This is the high-level, library-friendly API. It returns a structured result
    and can reuse a preloaded Whisper model to avoid repeated loads.

    Args:
        media_file: Path to the input media file.
        output_format: "txt" for sentences, or "srt"/"vtt" for subtitles.
        language: Whisper language code (e.g., "en", "es", "fr", "pt", "de", "it"). If None,
                  auto-detect. Codes outside `language_support.TAILORED_LANGUAGES` are
                  processed in generic mode (Whisper's own text, no language-specific rules).
        translate_to_english: If True, run Whisper with task="translate" (English output).
        single_call: If True, transcribe the whole file in one pass; otherwise chunk with overlap.
        model: Optional preloaded faster_whisper.WhisperModel instance to reuse.
        model_name: Model name to load if `model` is not provided.
        device: Device for Whisper, and for diarization unless `diarization_device` is set:
                "cpu" or "cuda" ("cuda" includes AMD GPUs with the ROCm image). If the GPU is
                missing or fails, a warning is logged and the step runs on the CPU.
        compute_type: Faster-Whisper compute type (e.g., "auto", "int8", "float16").
        beam_size: Beam size passed to transcription.
        cpu_threads: CPU threads for CTranslate2 (None = OMP_NUM_THREADS if set, else the
                     detected logical core count). Ignored when `model` is supplied.
        overlap_sec: Overlap (seconds) between chunks when chunking is used.
        quiet: Reduce log output from this function (caller controls logging handlers/levels).
        vad_filter: Enable voice activity detection during transcription.
        vad_speech_pad_ms: VAD speech pad in milliseconds.
        write_output: If True, write a .txt, .srt or .vtt file to `output_dir` and set `output_path`.
                      If False, no files are written and `output_dir` may be None.
        output_dir: Directory to write outputs when `write_output=True`.
        enable_diarization: If True, perform speaker diarization for improved sentence boundaries.
        min_speakers: Minimum number of speakers (None for auto-detect).
        max_speakers: Maximum number of speakers (None for auto-detect).
        hf_token: Hugging Face token for pyannote model access (required for first-time download).
        diarization_device: Device for speaker diarization, "cpu" or "cuda" (None = same as
                            `device`). "cuda" includes AMD GPUs on a ROCm build of PyTorch.
        dump_merge_metadata: If True, also write sentence merge provenance to
                             `<basename>_merges.txt` in `output_dir` (requires `write_output=True`).

    Returns:
        TranscriptionResult: dict-like object with keys:
            - segments: List of {start: float, end: float, text: str}
            - sentences: List[Sentence] (for txt output; since v0.6.0)
            - detected_language: Optional[str]
            - output_path: Optional[str] (path to written file if `write_output=True`)
            - num_segments: int
            - elapsed_secs: float

    Raises:
        InvalidInputError: Input file missing/unreadable, unknown language code, or invalid args.
        ModelLoadError: Faster-Whisper model failed to load.
        TranscriptionError: Transcription failed.
        OutputWriteError: Failed to write output file.

    Examples:
        # Write a TXT file and get the output path
        from pathlib import Path
        from podscripter import transcribe

        res = transcribe("audio.mp3", output_format="txt", output_dir=Path("out"), write_output=True)
        print(res["output_path"])

        # Library-only usage: no files written
        res = transcribe("audio.mp3", output_format="txt", write_output=False)
        sentences = res["sentences"]
    """
    return _transcribe_with_sentences(
        media_file,
        output_dir,
        language,
        output_format,
        single_call,
        translate_to_english=translate_to_english,
        model=model,
        model_name=model_name,
        device=device,
        compute_type=compute_type,
        beam_size=beam_size,
        cpu_threads=cpu_threads,
        overlap_sec=overlap_sec,
        quiet=quiet,
        vad_filter=vad_filter,
        vad_speech_pad_ms=vad_speech_pad_ms,
        write_output=write_output,
        enable_diarization=enable_diarization,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        hf_token=hf_token,
        diarization_device=diarization_device,
        dump_merge_metadata=dump_merge_metadata,
    )

def _display_transcription_info(media_file, model_name, language, beam_size, compute_type, output_format, translate_to_english: bool, *, cpu_threads: int | None = None, gpu_status: str = "disabled"):
    logger.info("\n" + "="*60)
    logger.info("TRANSCRIPTION PARAMETERS")
    logger.info("="*60)
    logger.info(f"File name:        {Path(media_file).name}")
    logger.info(f"Model:            {_whisper_display_name(model_name)}")
    if language is None:
        language_desc = "Auto-detect"
    elif translate_to_english:
        # Output is English, so the source language's mode does not apply.
        language_desc = language
    else:
        language_desc = language + _language_mode_label(language)
    logger.info(f"Language:         {language_desc}")
    logger.info(f"Task:             {'translate' if translate_to_english else 'transcribe'}")
    logger.info(f"Beam size:        {beam_size}")
    logger.info(f"Compute type:     {compute_type}")
    if cpu_threads is not None:
        logger.info(f"CPU threads:      {cpu_threads}")
    logger.info(f"GPU:              {gpu_status}")
    logger.info(f"Output format:    {output_format}")
    logger.info("="*60 + "\n")

def _split_audio_with_overlap(media_file: str, chunk_length_sec: int = DEFAULT_CHUNK_SEC, overlap_sec: int = DEFAULT_OVERLAP_SEC, chunk_dir: Path | None = None):
    audio = AudioSegment.from_file(media_file)
    media_path = Path(media_file)
    out_dir = chunk_dir or media_path.parent
    base_name = media_path.stem
    chunk_infos = []
    chunk_ms = chunk_length_sec * 1000
    overlap_ms = max(0, overlap_sec * 1000)
    step_ms = max(1, chunk_ms - overlap_ms)
    idx = 0
    for start_ms in range(0, len(audio), step_ms):
        end_ms = min(start_ms + chunk_ms, len(audio))
        chunk = audio[start_ms:end_ms]
        chunk_path = out_dir / f"{base_name}_chunk_{idx}.wav"
        chunk.export(str(chunk_path), format="wav")
        chunk_infos.append({'path': str(chunk_path),'start_sec': start_ms / 1000.0,'duration_sec': (end_ms - start_ms) / 1000.0})
        idx += 1
        if end_ms >= len(audio):
            break
    return chunk_infos

def _write_merge_metadata_dump(merge_metadata, output_file: str):
    """
    Write merge metadata debug dump to file.
    
    Args:
        merge_metadata: List of MergeMetadata objects
        output_file: Path to output file
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Sentence Merge Metadata Report\n")
        f.write("=" * 60 + "\n\n")
        
        # Count merges by type
        merge_counts = {}
        skipped_counts = {}
        for m in merge_metadata:
            if m.reason.startswith('skipped:'):
                skipped_counts[m.merge_type] = skipped_counts.get(m.merge_type, 0) + 1
            else:
                merge_counts[m.merge_type] = merge_counts.get(m.merge_type, 0) + 1
        
        # Summary
        total_merges = sum(merge_counts.values())
        total_skipped = sum(skipped_counts.values())
        f.write(f"Total merges applied: {total_merges}\n")
        f.write(f"Total merges skipped: {total_skipped}\n\n")
        
        if merge_counts:
            f.write("Merges by type:\n")
            for mtype, count in sorted(merge_counts.items()):
                f.write(f"  - {mtype}: {count}\n")
            f.write("\n")
        
        if skipped_counts:
            f.write("Skipped merges by type:\n")
            for mtype, count in sorted(skipped_counts.items()):
                f.write(f"  - {mtype}: {count}\n")
            f.write("\n")
        
        # Detailed merge information
        f.write("=" * 60 + "\n")
        f.write("Detailed Merge Information\n")
        f.write("=" * 60 + "\n\n")
        
        merge_num = 1
        skip_num = 1
        
        for m in merge_metadata:
            if m.reason.startswith('skipped:'):
                f.write(f"Skipped Merge #{skip_num}: {m.merge_type}\n")
                f.write(f"  Sentences: {m.sentence1_idx} + {m.sentence2_idx}\n")
                f.write(f"  Reason: {m.reason}\n")
                f.write(f"  Before (sent1): \"{m.before_text1}\"\n")
                f.write(f"  Before (sent2): \"{m.before_text2}\"\n")
                if m.speaker1 or m.speaker2:
                    f.write(f"  Speakers: {m.speaker1} vs {m.speaker2}\n")
                f.write("\n")
                skip_num += 1
            else:
                f.write(f"Merge #{merge_num}: {m.merge_type}\n")
                f.write(f"  Sentences: {m.sentence1_idx} + {m.sentence2_idx}\n")
                f.write(f"  Reason: {m.reason}\n")
                f.write(f"  Before (sent1): \"{m.before_text1}\"\n")
                f.write(f"  Before (sent2): \"{m.before_text2}\"\n")
                f.write(f"  After: \"{m.after_text}\"\n")
                if m.speaker1 or m.speaker2:
                    speaker_info = f"{m.speaker1}" if m.speaker1 == m.speaker2 else f"{m.speaker1} + {m.speaker2}"
                    f.write(f"  Speakers: {speaker_info}\n")
                f.write("\n")
                merge_num += 1


# A sentence that starts with a number, but not a list item ("5. Utiliza", "5) Utiliza").
_LEADING_NUMBER_RE = re.compile(r'[¿¡"\'(]*(?!\d+[.)]\s)\d')


def _write_txt(sentences, output_file, language: str | None = None):
    """
    Write sentences to TXT file with speaker-aware paragraph breaks.
    
    v0.6.0: Splits utterances from different speakers within the same sentence
            into separate paragraphs. Ensures proper capitalization.
    v0.4.0: Simplified - no longer splits sentences since SentenceSplitter handles all boundaries.
    
    Args:
        sentences: List of Sentence objects (or strings for backward compat)
        output_file: Path to output file
        language: Language code for domain fixing
    """
    def _capitalize_first_letter(text: str) -> str:
        """Capitalize the first letter of a sentence if it's lowercase, handling special chars.

        A sentence that starts with a domain is left alone ("www.tierragrata.org
        tiene…", not "Www.…"; v0.16.2, #20), and so is one that starts with a
        number ("29 dólares al mes.", v0.19.2, #27) unless it is a list item
        ("5. utiliza…" -> "5. Utiliza…").
        """
        if not text:
            return text
        first_token = text.lstrip('¿¡"\'(').split(maxsplit=1)
        if first_token and mask_domains(first_token[0], use_exclusions=True, language=language) != first_token[0]:
            return text
        if _LEADING_NUMBER_RE.match(text):
            return text
        # Find the first alphabetic character
        for i, char in enumerate(text):
            if char.isalpha():
                # Only capitalize if it's currently lowercase
                if char.islower():
                    return text[:i] + char.upper() + text[i+1:]
                else:
                    # Already capitalized, return as-is
                    return text
        return text
    
    def _fix_mid_sentence_capitals(text: str) -> str:
        """
        Fix incorrectly capitalized words mid-sentence.
        The punctuation restorer sometimes capitalizes common words (connectors, articles) mid-sentence.
        Examples:
          - "best Y aquí" -> "best y aquí"
          - "best. Y aquí" -> "best. y aquí"

        Strategy: Lowercase common function words for the transcript's language when
        preceded by space/punctuation (not hyphens). _capitalize_first_letter()
        will re-capitalize the first word if it's truly at sentence start.
        """
        import re
        common_words = _MID_SENTENCE_LOWERCASE_WORDS.get(language or '', ())

        # Lowercase these words only when they appear MID-SENTENCE (not at sentence starts)
        # After sentence-ending punctuation (.!?), words should stay capitalized as they start new sentences
        # This prevents lowercasing letters in acronyms like "B-E-S-T"
        for word in common_words:
            # Pattern 1: After mid-sentence punctuation (,;:) - always lowercase
            text = re.sub(r'([,;:])(\s*)' + word + r'\b', r'\1\2' + word.lower(), text)
            # Pattern 2: After space NOT preceded by sentence-ending punctuation (.!?)
            # This handles mid-sentence cases like "café Y el agua" → "café y el agua"
            # But preserves "dos. En vez" (En stays capitalized as sentence start)
            text = re.sub(r'(?<![.!?])(\s)' + word + r'\b', r'\1' + word.lower(), text)
        
        return text

    def _space_after_terminals(text: str) -> str:
        """SAFETY NET: ensure a space after sentence-ending punctuation.

        Catches concatenations that slipped through earlier stages. Contiguous
        domains are masked first so the regex cannot split them. Relying on
        fix_spaced_domains() alone to rejoin them is not enough: it repairs only
        "label. tld", never a "www. " prefix (v0.16.1, #21), it rejoins nothing
        for generic languages ("so. Io" -> "so.io" would corrupt Italian), and
        Portuguese suppresses the ".com" rejoin ("acabou. Com ele"). It still runs
        for domains that arrived already spaced, but before unmasking: otherwise
        it reads a domain's TLD as a new label and glues on the next sentence
        ("exemple.fr. De plus" -> "exemple.fr.de plus").

        In English, dotted abbreviations are masked too, with the same token,
        so unmask_domains() restores them (v0.16.2, #20).
        """
        text = mask_domains(text, use_exclusions=True, language=language)
        if language in _COMPACT_ABBREVIATION_LANGUAGES:
            text = _DOTTED_ABBREVIATION_RE.sub(
                lambda m: m.group(0)[:-1].replace('.', SINGLE_MASK) + '.', text
            )
        text = re.sub(rf'([.!?])([A-Z{UPPER_ACCENTED}a-z{LOWER_ACCENTED}¿¡])', r'\1 \2', text)
        text = fix_spaced_domains(text, use_exclusions=True, language=language)
        return unmask_domains(text)

    with open(output_file, "w") as f:
        prev_speaker = None
        sentences_with_speaker_changes = 0
        
        for sentence_obj in sentences:
            # Handle backward compatibility with string sentences
            if not isinstance(sentence_obj, Sentence):
                s = (sentence_obj or "").strip()
                if s:
                    s = _space_after_terminals(s)
                    s = _fix_mid_sentence_capitals(s)
                    s = _capitalize_first_letter(s)
                    f.write(f"{s}\n\n")
                continue
            
            # Check if this sentence contains multiple speakers
            if sentence_obj.has_speaker_changes():
                sentences_with_speaker_changes += 1
                
                # Merge consecutive utterances from the same speaker, then split by speaker changes
                merged_utterances = []
                current_utterance = None
                
                for utterance in sentence_obj.utterances:
                    if not utterance.text or not utterance.text.strip():
                        continue
                    
                    if current_utterance is None:
                        current_utterance = {
                            'text': utterance.text,
                            'speaker': utterance.speaker
                        }
                    elif current_utterance['speaker'] == utterance.speaker:
                        # Same speaker - merge
                        current_utterance['text'] += ' ' + utterance.text
                    else:
                        # Different speaker - save current and start new
                        merged_utterances.append(current_utterance)
                        current_utterance = {
                            'text': utterance.text,
                            'speaker': utterance.speaker
                        }
                
                # Don't forget the last one
                if current_utterance:
                    merged_utterances.append(current_utterance)
                
                # FIX (v0.6.0): Only split if all utterances are substantial (≥3 words)
                # This prevents excessive fragmentation from short interjections
                MIN_UTTERANCE_WORDS = 3
                all_substantial = all(
                    len(u['text'].split()) >= MIN_UTTERANCE_WORDS 
                    for u in merged_utterances
                )
                
                if all_substantial and len(merged_utterances) > 1:
                    # All utterances are substantial - split them
                    for idx, merged in enumerate(merged_utterances):
                        text = merged['text'].strip()
                        if text:
                            text = _space_after_terminals(text)
                            text = _fix_mid_sentence_capitals(text)
                            # Capitalize each utterance since they become separate paragraphs
                            text = _capitalize_first_letter(text)
                            f.write(f"{text}\n\n")
                            prev_speaker = merged['speaker']
                else:
                    # Some utterances are too short - keep sentence together
                    full_text = sentence_obj.text.strip()
                    if full_text:
                        full_text = _space_after_terminals(full_text)
                        full_text = _fix_mid_sentence_capitals(full_text)
                        full_text = _capitalize_first_letter(full_text)
                        f.write(f"{full_text}\n\n")
                        prev_speaker = sentence_obj.get_first_speaker()
            else:
                # Single speaker sentence - write as one paragraph
                s = (sentence_obj.text or "").strip()
                if not s:
                    continue
                
                s = _space_after_terminals(s)
                s = _fix_mid_sentence_capitals(s)
                s = _capitalize_first_letter(s)
                f.write(f"{s}\n\n")
                prev_speaker = sentence_obj.get_first_speaker()
        
        logger.debug(f"Found {sentences_with_speaker_changes} sentences with speaker changes")

def _format_cue_timestamp(seconds: float, ms_sep: str) -> str:
    """Format seconds as HH:MM:SS<ms_sep>mmm (',' for SRT, '.' for WebVTT)."""
    total_ms = max(0, round(float(seconds) * 1000))
    h, rem = divmod(total_ms, 3_600_000); m, rem = divmod(rem, 60_000); s, ms = divmod(rem, 1000)
    return f"{h:02}:{m:02}:{s:02}{ms_sep}{ms:03}"

def _write_srt(segments, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = _format_cue_timestamp(seg['start'], ","); end = _format_cue_timestamp(seg['end'], ","); text = seg['text'].strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")

def _write_vtt(segments, output_file):
    """Write segments as a WebVTT file (UTF-8, as the spec requires)."""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        for seg in segments:
            text = (seg['text'] or "").strip()
            if not text:
                continue
            # Cue text is markup: escape it, and collapse blank lines (a blank line ends the cue)
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            text = re.sub(r"\n\s*\n+", "\n", text)
            start = _format_cue_timestamp(seg['start'], "."); end = _format_cue_timestamp(seg['end'], ".")
            f.write(f"{start} --> {end}\n{text}\n\n")

def _write_raw(segments, output_file, detected_language: str | None = None, task: str = "transcribe"):
    """Write raw transcription data for debugging purposes."""
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(f"Language: {detected_language or 'unknown'}\n")
        f.write(f"Task: {task}\n")
        f.write(f"Number of segments: {len(segments)}\n")
        f.write("=" * 50 + "\n\n")
        
        for i, segment in enumerate(segments, 1):
            start = segment.get('start', 0.0)
            end = segment.get('end', 0.0)
            text = segment.get('text', '').strip()
            f.write(f"Segment {i}: {start:.2f}s - {end:.2f}s\n")
            f.write(f"Text: {text}\n\n")

def _validate_paths(media_file: str, output_dir: str) -> tuple[Path, Path]:
    media_path = Path(media_file)
    if not media_path.exists() or not media_path.is_file():
        raise InvalidInputError(f"Input file does not exist or is not a file: {media_file}")
    if not os.access(media_path, os.R_OK):
        raise InvalidInputError(f"Input file is not readable: {media_file}")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=str(out_dir), delete=True):
        pass
    return media_path, out_dir

def _normalize_srt_cues(
    segments: list[dict], *,
    max_duration: float = 5.0,
    min_gap: float = 0.25,
    min_duration: float = 2.0,
    chars_per_second: float = 15.0,
) -> list[dict]:
    if not segments:
        return segments
    normalized: list[dict] = []
    n = len(segments)
    for i, seg in enumerate(segments):
        start = float(seg["start"]); end = float(seg["end"]) if seg.get("end") is not None else start
        text = (seg.get("text", "") or "").strip()
        # Desired duration based on reading speed, clamped between min/max
        desired_duration = max(min_duration, min(max_duration, (len(text) / chars_per_second) if text else min_duration))
        desired_end = start + desired_duration
        # Clamp to max duration from start and reading-time target
        end = min(end, start + max_duration, desired_end)
        if i < n - 1:
            next_start = float(segments[i + 1]["start"])
            # Ensure a small gap to the next cue
            candidate_end = next_start - min_gap
            if candidate_end > start:
                end = min(end, candidate_end)
        # Ensure a visible minimum duration
        if end <= start:
            end = start + min_duration
        normalized.append({"start": start, "end": end, "text": text})
    return normalized

def _transcribe_file(model, audio_path: str, language, beam_size: int, prev_prompt: str | None = None, *, translate_to_english: bool = False, vad_filter: bool = DEFAULT_VAD_FILTER, vad_speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS):
    task = "translate" if translate_to_english else "transcribe"
    kwargs = {"language": language,"beam_size": beam_size,"vad_filter": vad_filter,"condition_on_previous_text": True, "task": task}
    if vad_filter:
        kwargs["vad_parameters"] = {"speech_pad_ms": int(max(0, vad_speech_pad_ms))}
    if prev_prompt:
        kwargs["initial_prompt"] = prev_prompt
    segments, info = model.transcribe(audio_path, **kwargs)
    return segments, info

def _dedupe_segments(global_segments, last_end: float, epsilon: float = DEDUPE_EPSILON_SEC):
    out = []; new_last = last_end
    for g_start, g_end, text in global_segments:
        if g_end <= new_last + epsilon:
            continue
        out.append({"start": g_start, "end": g_end, "text": text}); new_last = max(new_last, g_end)
    return out, new_last

def _accumulate_segments(model_segments, chunk_start: float, last_end: float, epsilon: float = DEDUPE_EPSILON_SEC):
    global_segs = []
    for seg in model_segments:
        g_start = chunk_start + float(seg.start); g_end = chunk_start + float(seg.end)
        global_segs.append((g_start, g_end, seg.text))
    deduped, new_last = _dedupe_segments(global_segs, last_end, epsilon)
    # Join segments with single newlines to preserve boundaries while allowing sentence assembly
    # Single newlines allow the punctuation logic to see segment boundaries and merge intelligently
    text = "\n".join(d["text"].strip() for d in deduped)
    return deduped, text, new_last

def _letters_only(text: str) -> str:
    """Lowercase without spaces and punctuation, to compare text in any language."""
    return re.sub(r"[\W_]+", "", text.lower())


def _is_looping(text: str, text_before: str = "") -> bool:
    """
    True if Whisper is stuck on a phrase, as in "Gracias. Gracias. Gracias. Gracias. Gracias."

    People repeat short words too ("No, no, no, no, no."), so repeats only count when they add up
    to LOOP_MIN_LETTERS. Repeats that start in `text_before` count if they go on in `text`.
    """
    before = _letters_only(text_before)
    letters = before + _letters_only(text)
    return any(
        len(m.group()) >= min_letters and m.end() > len(before)
        for times, min_letters in LOOP_MIN_LETTERS.items()
        for m in re.finditer(rf"(.{{2,60}}?)\1{{{times - 1},}}", letters)
    )


def _punctuation_density(text: str) -> float:
    """Punctuation marks per 100 letters."""
    return 100 * len(re.findall(r"[.,;:!?…。、，！？؟،।]", text)) / max(1, len(_letters_only(text)))


def _has_words_of(text: str, other: str) -> bool:
    """True if `text` has the words of `other` in the same order. It may have more."""
    letters, other_letters = _letters_only(text), _letters_only(other)
    blocks = difflib.SequenceMatcher(None, letters, other_letters, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) >= RETRY_MIN_SAME_WORDS * len(other_letters)


class _WindowRetryModel(WhisperModel):
    """
    Whisper that redoes a 30 s window when it repeats itself or stops writing punctuation.

    Each window gets the previous text as context (`condition_on_previous_text`). That keeps the
    style steady, but problems too: a repeated phrase, or text without punctuation, becomes the
    context of the next window and spreads, sometimes to the end of the file. It happens most
    with `large-v3`. Other windows are not changed.
    """

    # Called by faster-whisper once per window. Not documented API: test_whisper_window_retry.py
    # fails if a new version changes it.
    def generate_with_fallback(self, encoder_output, prompt, tokenizer, options):
        def generate(window_prompt, window_options):
            return super(_WindowRetryModel, self).generate_with_fallback(encoder_output, window_prompt, tokenizer, window_options)

        def text_of(attempt):
            return tokenizer.decode(attempt[0].sequences_ids[0])

        # A prompt is a start token, the previous text, and then the part that is always there.
        bare_prompt = self.get_prompt(tokenizer, [], without_timestamps=options.without_timestamps)
        previous_text = prompt[1:-len(bare_prompt)]
        text_before = tokenizer.decode(previous_text[-RETRY_PROMPT_TOKENS:])

        def loops(attempt):
            max_ratio = options.compression_ratio_threshold
            return _is_looping(text_of(attempt), text_before) or (max_ratio is not None and attempt[3] > max_ratio)

        # First without faster-whisper's own retries: they keep the previous text and pick words
        # at random, so they are slow and differ from run to run.
        once = replace(options, temperatures=options.temperatures[:1])
        first = generate(prompt, once)

        if loops(first):
            # Without previous text the words are right, but the style can change to short
            # fragments. With the end of it the style stays, but speech can get lost.
            right_words = generate(bare_prompt, options)
            if len(previous_text) > RETRY_PROMPT_TOKENS:
                short_prompt = self.get_prompt(tokenizer, previous_text[-RETRY_PROMPT_TOKENS:], without_timestamps=options.without_timestamps)
                right_style = generate(short_prompt, once)
                if not loops(right_style) and _has_words_of(text_of(right_style), text_of(right_words)):
                    logger.debug("Whisper repeated itself, redid 30 s with the end of the previous text")
                    return right_style
            logger.debug("Whisper repeated itself, redid 30 s without the previous text")
            return right_words

        text = text_of(first)
        if (
            len(_letters_only(text)) >= 100
            and _punctuation_density(text) < MIN_PUNCTUATION
            and _punctuation_density(tokenizer.decode(previous_text)) > 0  # not a language that has none
        ):
            redone = generate(bare_prompt, once)
            redone_text = text_of(redone)
            if not loops(redone) and _punctuation_density(redone_text) >= MIN_PUNCTUATION and _has_words_of(text, redone_text):
                logger.debug("Whisper stopped writing punctuation, redid 30 s without the previous text")
                return redone

        unsure = options.log_prob_threshold is not None and first[1] < options.log_prob_threshold
        silent = options.no_speech_threshold is not None and first[0].no_speech_prob > options.no_speech_threshold
        return generate(prompt, options) if unsure and not silent else first


def _load_model(model_name: str, device: str, compute_type: str, cpu_threads: int) -> WhisperModel:
    return _WindowRetryModel(model_name, device=device, compute_type=compute_type, cpu_threads=cpu_threads)


def _convert_speaker_timestamps_to_char_positions(
    speaker_boundaries: list[float],
    whisper_segments: list[dict],
    text: str
) -> list[int]:
    """
    Convert speaker boundary timestamps (seconds) to character positions in the text.
    
    Speaker diarization returns timestamps when speakers change. To use these for
    sentence splitting, we need to map them to character positions in the concatenated
    text, which is what the punctuation restorer uses.
    
    For each speaker boundary timestamp:
    1. Find the Whisper segment whose time range contains or is closest to the boundary
    2. Map that to the character position where that segment ends in the text
    
    Args:
        speaker_boundaries: List of timestamps (seconds) where speakers change
        whisper_segments: List of Whisper segment dicts with 'start', 'end', 'text' fields
        text: The full concatenated text from all segments
        
    Returns:
        List of character positions corresponding to speaker boundaries
    """
    if not speaker_boundaries or not whisper_segments:
        return []
    
    # Build a mapping of segment index to character end position
    # This mirrors the logic in _extract_segment_boundaries from punctuation_restorer.py
    segment_char_positions = []
    position = 0
    for seg in whisper_segments:
        seg_text = seg.get('text', '').strip()
        if not seg_text:
            continue
        position += len(seg_text)
        segment_char_positions.append({
            'start': seg.get('start', 0),
            'end': seg.get('end', 0),
            'char_end': position,
            'text': seg_text
        })
        position += 1  # Account for separator (space or newline)
    
    if not segment_char_positions:
        return []
    
    # For each speaker boundary, find the best matching segment
    char_positions = []
    for boundary_time in speaker_boundaries:
        best_segment = None
        min_distance = float('inf')
        segment_idx = -1
        
        for idx, seg_info in enumerate(segment_char_positions):
            seg_start = seg_info['start']
            seg_end = seg_info['end']
            
            # Check if boundary falls within this segment
            if seg_start <= boundary_time <= seg_end:
                best_segment = seg_info
                segment_idx = idx
                break
            
            # Otherwise, find the segment whose end is closest to (but not after) the boundary
            # This handles cases where the speaker change happens in a gap between segments
            if seg_end <= boundary_time:
                distance = boundary_time - seg_end
                if distance < min_distance:
                    min_distance = distance
                    best_segment = seg_info
                    segment_idx = idx
        
        # If no segment ends before the boundary, use the first segment after it
        if best_segment is None:
            for idx, seg_info in enumerate(segment_char_positions):
                if seg_info['start'] >= boundary_time:
                    best_segment = seg_info
                    segment_idx = idx
                    break
        
        if best_segment:
            char_positions.append(best_segment['char_end'])
    
    # Remove duplicates while preserving order
    seen = set()
    unique_positions = []
    for pos in char_positions:
        if pos not in seen:
            seen.add(pos)
            unique_positions.append(pos)
    
    return unique_positions


def _is_whisper_continuation(previous_text: str, text: str) -> bool:
    """True if Whisper text continues the previous segment's sentence.

    "...una familia necesita 365" -> "dólares al mes." starts lowercase after a
    segment with no terminal punctuation: one speaker's sentence that Whisper cut
    in two, not a reply.
    """
    return (
        bool(previous_text)
        and not re.search(r'[.?!…]["»”)]*$', previous_text.rstrip())
        and text[:1].islower()
    )


def _corroborating_whisper_segment(spk_seg: dict, whisper_char_positions: list[dict]) -> tuple[int, float] | None:
    """(index, coverage) of the Whisper segment that corroborates a short speaker segment, or None.

    Corroborated means the speaker segment covers at least
    SHORT_SEGMENT_MIN_WHISPER_COVERAGE of that Whisper segment's duration (the
    best-covered one), and that Whisper segment is not a continuation of the
    previous one. A short genuine reply usually is its own Whisper segment; a
    misattributed sliver inside someone's sentence covers a small share of it.
    """
    best_idx, best_coverage = None, 0.0
    for idx, whisp in enumerate(whisper_char_positions):
        whisp_duration = whisp['end'] - whisp['start']
        if whisp_duration <= 0:
            continue
        overlap = min(spk_seg.get('end', 0), whisp['end']) - max(spk_seg.get('start', 0), whisp['start'])
        coverage = overlap / whisp_duration
        if coverage > best_coverage:
            best_idx, best_coverage = idx, coverage
    if best_idx is None or best_coverage < SHORT_SEGMENT_MIN_WHISPER_COVERAGE:
        return None
    previous_text = whisper_char_positions[best_idx - 1]['text'] if best_idx > 0 else ''
    if _is_whisper_continuation(previous_text, whisper_char_positions[best_idx]['text']):
        return None
    return best_idx, best_coverage


def _convert_speaker_segments_to_char_ranges(
    speaker_segments: list[dict],
    whisper_segments: list[dict],
    text: str
) -> list[dict]:
    """
    Convert speaker segments (with start/end times and speaker labels) to character ranges.
    
    Speaker diarization returns segments with time ranges and speaker labels.
    To use this for sentence splitting, we need to map these to character positions
    in the concatenated text.
    
    Args:
        speaker_segments: List of speaker segment dicts with 'start', 'end', 'speaker' fields
        whisper_segments: List of Whisper segment dicts with 'start', 'end', 'text' fields
        text: The full concatenated text from all segments
        
    Returns:
        List of dicts with:
        - start_char: character position where speaker segment starts
        - end_char: character position where speaker segment ends
        - speaker: speaker label
    """
    if not speaker_segments or not whisper_segments:
        return []
    
    # Build a mapping of Whisper segments to character positions
    # This mirrors the logic in _convert_speaker_timestamps_to_char_positions
    # CRITICAL FIX (v0.5.1): Must normalize segment text the same way all_text was normalized
    # Otherwise character positions won't align with the normalized text
    from punctuation_restorer import _normalize_initials_and_acronyms
    
    whisper_char_positions = []
    position = 0
    for idx, seg in enumerate(whisper_segments):
        seg_text = seg.get('text', '').strip()
        if not seg_text:
            continue
        
        # CRITICAL: Apply EXACT same normalizations that were applied to all_text
        # 1. Normalize initials and acronyms (e.g., "C. S. Lewis" -> "C.S. Lewis")
        seg_text = _normalize_initials_and_acronyms(seg_text)
        # 2. Normalize whitespace (multiple spaces/tabs/newlines -> single space)
        import re
        seg_text = re.sub(r'\s+', ' ', seg_text.strip())
        
        char_start = position
        position += len(seg_text)
        whisper_char_positions.append({
            'start': seg.get('start', 0),
            'end': seg.get('end', 0),
            'char_start': char_start,
            'char_end': position,
            'text': seg_text,
            'whisper_idx': idx
        })
        position += 1  # Account for separator (space or newline)
    
    if not whisper_char_positions:
        return []
    
    logger.debug(f"Built {len(whisper_char_positions)} Whisper char positions, total text length: {position}")
    logger.debug(f"Provided text length: {len(text)}, calculated position: {position}")
    if abs(len(text) - position) > 10:
        logger.warning(f"Text length mismatch! Provided: {len(text)}, calculated: {position}, diff: {len(text) - position}")
    
    # Each Whisper segment goes wholly to the speaker with the most overlap.
    # v0.5.2 split a segment that overlapped several speakers at a time-proportional
    # character position, to keep turns that fell inside a segment. Whisper starts a
    # new segment at a turn change, so those splits cut one person's phrase or word
    # into fragments ("las tareas de la. / Escuela rápido", "S. / í."). v0.17.1: of
    # 47 such splits in six hand-labeled Spanish episodes, none was a turn inside
    # the segment; the change was at a segment edge, or there was none, and the most
    # overlap named the segment's speaker every time it was known (#6).

    # Filter out short speaker segments unless Whisper corroborates them.
    # v0.6.0 dropped segments < 0.5s; v0.6.0.1 raised that to 1.3s after a 1.28s
    # segment in the middle of one person's sentence split it across speakers
    # ("Errores en español. / Entonces, yo siempre les digo,"). The flat 1.3s also
    # dropped every genuine short reply ("Sí.", "Noviembre."), merging it into the
    # other speaker's paragraph (#7). v0.17.0: a short segment is kept when it
    # covers most of its own Whisper segment (_corroborating_whisper_segment()),
    # and then it claims that Whisper segment wholly, whatever the overlaps say,
    # and nothing else. A mid-sentence misattribution covers a small share of a
    # long Whisper segment, so it is still dropped.
    MIN_SEGMENT_DURATION = 1.3
    filtered_speaker_segments = []
    claimed_whisper_segments = {}  # whisper_char_positions index -> (coverage, speaker)
    for spk_seg in speaker_segments:
        duration = spk_seg.get('end', 0) - spk_seg.get('start', 0)
        if duration >= MIN_SEGMENT_DURATION:
            filtered_speaker_segments.append(spk_seg)
            continue
        corroboration = _corroborating_whisper_segment(spk_seg, whisper_char_positions)
        if corroboration is None:
            logger.debug(f"Filtered out short speaker segment: {duration:.2f}s < {MIN_SEGMENT_DURATION}s")
            continue
        whisp_pos, coverage = corroboration
        # Two short segments of different speakers can claim one Whisper segment; the better cover wins
        if whisp_pos not in claimed_whisper_segments or coverage > claimed_whisper_segments[whisp_pos][0]:
            claimed_whisper_segments[whisp_pos] = (coverage, spk_seg.get('speaker', 'UNKNOWN'))
        logger.debug(f"Kept short speaker segment {duration:.2f}s ({spk_seg.get('speaker')}): "
                     f"covers {coverage:.0%} of Whisper segment {whisper_char_positions[whisp_pos]['whisper_idx']}")

    logger.debug(f"Filtered speaker segments: {len(speaker_segments)} -> {len(filtered_speaker_segments)} "
                 f"(+{len(claimed_whisper_segments)} Whisper segments claimed by short segments)")
    speaker_segments = filtered_speaker_segments

    speaker_char_ranges = []

    for whisp_pos, whisp_info in enumerate(whisper_char_positions):
        if whisp_pos in claimed_whisper_segments:
            speaker_char_ranges.append({
                'start_char': whisp_info['char_start'],
                'end_char': whisp_info['char_end'],
                'speaker': claimed_whisper_segments[whisp_pos][1]
            })
            continue

        whisp_start = whisp_info['start']
        whisp_end = whisp_info['end']

        # Total overlap per speaker; an overlap under 0.3s is noise, and a
        # Whisper segment with no real overlap gets no speaker
        overlap_by_speaker = {}
        for spk_seg in speaker_segments:
            overlap = min(whisp_end, spk_seg.get('end', 0)) - max(whisp_start, spk_seg.get('start', 0))
            if overlap < 0.3:
                continue
            spk_label = spk_seg.get('speaker', 'UNKNOWN')
            overlap_by_speaker[spk_label] = overlap_by_speaker.get(spk_label, 0) + overlap

        if not overlap_by_speaker:
            continue

        speaker = max(overlap_by_speaker, key=overlap_by_speaker.get)
        speaker_char_ranges.append({
            'start_char': whisp_info['char_start'],
            'end_char': whisp_info['char_end'],
            'speaker': speaker
        })
        if len(overlap_by_speaker) > 1:
            logger.debug(f"Whisper seg {whisp_info['whisper_idx']} [{whisp_start:.2f}s-{whisp_end:.2f}s]: "
                         f"{speaker} has the most overlap of {len(overlap_by_speaker)} speakers")
    
    # Sort by character position
    speaker_char_ranges.sort(key=lambda r: r['start_char'])
    
    # Merge consecutive ranges from the same speaker
    # This consolidates ranges that may have been split across Whisper segments
    if speaker_char_ranges:
        merged_ranges = []
        current_range = speaker_char_ranges[0].copy()
        
        for next_range in speaker_char_ranges[1:]:
            if (next_range['speaker'] == current_range['speaker'] and 
                next_range['start_char'] <= current_range['end_char'] + 1):
                # Same speaker and adjacent/overlapping - merge
                current_range['end_char'] = max(current_range['end_char'], next_range['end_char'])
            else:
                # Different speaker or gap - save current and start new
                merged_ranges.append(current_range)
                current_range = next_range.copy()
        
        # Don't forget the last range
        merged_ranges.append(current_range)
        speaker_char_ranges = merged_ranges
    
    logger.debug(f"Created {len(speaker_char_ranges)} speaker character ranges from {len(speaker_segments)} diarization segments")
    
    return speaker_char_ranges


def _assemble_sentences(all_text: str, all_segments: list[dict], lang_for_punctuation: str | None, quiet: bool, speaker_segments: list[dict] | None = None) -> tuple[list[Sentence], list]:
    # Normalize person initials and organizational acronyms for ALL languages
    # This prevents false sentence breaks when names like "C.S. Lewis" or "J.K. Rowling"
    # appear in non-English transcriptions (e.g., Spanish podcasts discussing English authors)
    from punctuation_restorer import _normalize_initials_and_acronyms
    all_text = _normalize_initials_and_acronyms(all_text)
    
    # CRITICAL FIX (v0.4.3): Normalize whitespace BEFORE calculating speaker_word_ranges
    # This ensures word indices in speaker_word_ranges match the normalized text
    # that will be used by restore_punctuation(). Without this, speaker boundaries
    # are calculated on text with inconsistent spacing, then the text is normalized
    # inside restore_punctuation(), causing word index misalignment.
    # Bug: Speaker boundaries not triggering splits (e.g., Andrea/Nate in Episodio212)
    all_text = re.sub(r'\s+', ' ', all_text.strip())
    
    # v0.4.0: Convert speaker segments to word ranges for SentenceSplitter
    # SentenceSplitter now handles all boundary logic using full segment information
    speaker_word_ranges = None
    if speaker_segments and all_segments:
        # First convert to character ranges
        speaker_char_ranges = _convert_speaker_segments_to_char_ranges(
            speaker_segments, all_segments, all_text
        )
        if speaker_char_ranges and not quiet:
            logger.debug(f"Converted {len(speaker_segments)} speaker segments to {len(speaker_char_ranges)} char ranges")
        
        # Then convert character ranges to word indices
        if speaker_char_ranges:
            from punctuation_restorer import _convert_char_ranges_to_word_ranges
            speaker_word_ranges = _convert_char_ranges_to_word_ranges(all_text, speaker_char_ranges)
            
            if speaker_word_ranges and not quiet:
                logger.debug(f"Converted {len(speaker_char_ranges)} char ranges to {len(speaker_word_ranges)} word ranges")
                if len(speaker_word_ranges) > 0:
                    logger.debug(f"First word range: {speaker_word_ranges[0]}")
                    logger.debug(f"Last word range: {speaker_word_ranges[-1]}")
                    # Count speaker changes
                    speaker_changes = 0
                    for i in range(len(speaker_word_ranges) - 1):
                        if speaker_word_ranges[i]['speaker'] != speaker_word_ranges[i+1]['speaker']:
                            speaker_changes += 1
                    logger.debug(f"Speaker word ranges contain {speaker_changes} speaker changes")
    
    # Process the entire text using unified SentenceSplitter (v0.4.0+)
    # Pass full Whisper segments and speaker segments (not just boundaries)
    # SentenceSplitter handles all boundary evaluation and punctuation tracking
    from punctuation_restorer import restore_punctuation
    
    if not quiet and speaker_word_ranges:
        logger.debug(f"Calling restore_punctuation with {len(speaker_word_ranges)} speaker word ranges")
        logger.debug(f"Total words in all_text: {len(all_text.split())}")
    
    processed_text, pre_split_sentences = restore_punctuation(
        all_text,
        lang_for_punctuation or 'en',
        whisper_segments=all_segments,  # Pass full segments, not boundaries
        speaker_segments=speaker_word_ranges  # Word-indexed segments for speaker tracking
    )
    
    # v0.4.0: restore_punctuation() ALWAYS returns sentences (never None)
    # SentenceSplitter has already handled all boundary decisions
    sentences = pre_split_sentences if pre_split_sentences else [Sentence(text=processed_text, utterances=[], speaker=None)]
    
    if not quiet:
        logger.debug(f"restore_punctuation returned {len(sentences)} sentences")
    
    # v0.5.1 FIX: Apply formatting BEFORE sanitization
    # The sanitization process can change word counts (e.g., splitting "vendedores.ambulantes" into two words),
    # which would cause word position misalignment with speaker_word_ranges.
    # So we need to do speaker-aware formatting first, then sanitize after.
    from sentence_formatter import SentenceFormatter
    
    if not quiet:
        logger.debug(f"About to call SentenceFormatter with {len(sentences)} sentences")
        logger.debug(f"Speaker word ranges: {speaker_word_ranges is not None}")
        if speaker_word_ranges:
            logger.debug(f"Number of speaker word ranges: {len(speaker_word_ranges)}")
    
    formatter = SentenceFormatter(
        language=lang_for_punctuation or 'en',
        speaker_segments=speaker_word_ranges  # Use original word ranges before sanitization
    )
    sentences, merge_metadata = formatter.format(sentences)
    
    if not quiet:
        logger.debug(f"SentenceFormatter returned {len(sentences)} sentences and {len(merge_metadata)} merge operations")
    
    # Log merge summary
    if merge_metadata and not quiet:
        merge_counts = {}
        skipped_counts = {}
        for m in merge_metadata:
            if m.reason.startswith('skipped:'):
                skipped_counts[m.merge_type] = skipped_counts.get(m.merge_type, 0) + 1
            else:
                merge_counts[m.merge_type] = merge_counts.get(m.merge_type, 0) + 1
        
        if merge_counts:
            summary = ', '.join(f"{count} {mtype}" for mtype, count in merge_counts.items())
            logger.info(f"Applied merges: {summary}")
        if skipped_counts:
            summary = ', '.join(f"{count} {mtype}" for mtype, count in skipped_counts.items())
            logger.debug(f"Skipped merges (speaker boundaries): {summary}")
    
    # v0.5.0: Removed additional comprehensive domain merge loops
    # All domain merging is now handled by SentenceFormatter above

    # v0.5.0: Return both sentences and merge metadata
    return sentences, merge_metadata
def _run_whisper(
    model: WhisperModel, media_file: str, language: str | None, *, single_call: bool, beam_size: int,
    overlap_sec: int, translate_to_english: bool, vad_filter: bool, vad_speech_pad_ms: int, quiet: bool,
) -> tuple[str, list[dict], str | None]:
    """
    Transcribe the whole file with `model`, in one call or in overlapping chunks.

    Returns:
        (text, segments, detected language); the language is None unless it was auto-detected.

    Raises:
        TranscriptionError: If Whisper fails on any part
    """
    detected_language = None
    if single_call:
        if not quiet:
            logger.info("Transcribing full file in a single call (no manual chunking)...")
        all_text = ""; all_segments = []
        try:
            segments, info = _transcribe_file(model, media_file, language, beam_size, translate_to_english=translate_to_english, vad_filter=vad_filter, vad_speech_pad_ms=vad_speech_pad_ms)
            if language is None:
                detected_language = info.language
                if not quiet:
                    logger.info(f"Auto-detected language: {detected_language} (confidence: {info.language_probability:.2f})")
            accum, text, _ = _accumulate_segments(segments, 0.0, last_end=0.0)
            all_segments.extend(accum); all_text += (text + " ")
        except Exception as e:
            raise TranscriptionError(f"Error during transcription: {e}")
    else:
        if not quiet:
            logger.info("Splitting media into chunks with overlap...")
        all_text = ""; all_segments = []
        with TemporaryDirectory() as tmp_dir:
            chunk_infos = _split_audio_with_overlap(media_file, chunk_length_sec=DEFAULT_CHUNK_SEC, overlap_sec=overlap_sec, chunk_dir=Path(tmp_dir))
            if not quiet:
                logger.info("Transcribing chunks...")
            last_global_end = 0.0; prev_prompt = None
            for idx, info in enumerate(chunk_infos, 1):
                chunk_file = info['path']; chunk_start = info['start_sec']
                if not quiet:
                    logger.info(f"Transcribing chunk {idx}/{len(chunk_infos)}: {chunk_file} (start={chunk_start:.2f}s)")
                try:
                    segments, info = _transcribe_file(model, chunk_file, language, beam_size, prev_prompt=prev_prompt, translate_to_english=translate_to_english, vad_filter=vad_filter, vad_speech_pad_ms=vad_speech_pad_ms)
                    if idx == 1 and language is None:
                        detected_language = info.language
                        if not quiet:
                            logger.info(f"Auto-detected language: {detected_language} (confidence: {info.language_probability:.2f})")
                    chunk_segs, text, last_global_end = _accumulate_segments(segments, chunk_start, last_global_end)
                    all_segments.extend(chunk_segs); all_text += text.strip() + "\n"
                    prev_prompt = (all_text[-PROMPT_TAIL_CHARS:]).strip() if all_text else None
                except Exception as e:
                    raise TranscriptionError(f"Error during transcription: {e}")
                finally:
                    cf = Path(chunk_file)
                    if cf.exists():
                        cf.unlink()
    return all_text, all_segments, detected_language

def _transcribe_with_sentences(
    media_file: str,
    output_dir: str | Path | None,
    language: str | None,
    output_format: str,
    single_call: bool = False,
    *,
    translate_to_english: bool = False,
    model: WhisperModel | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    beam_size: int = DEFAULT_BEAM_SIZE,
    cpu_threads: int | None = None,
    overlap_sec: int = DEFAULT_OVERLAP_SEC,
    quiet: bool = False,
    vad_filter: bool = DEFAULT_VAD_FILTER,
    vad_speech_pad_ms: int = DEFAULT_VAD_SPEECH_PAD_MS,
    write_output: bool = True,
    enable_diarization: bool = False,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    hf_token: str | None = None,
    diarization_device: str | None = None,
    dump_merge_metadata: bool = False,
) -> TranscriptionResult:
    _t0 = time.time()
    if output_format not in OUTPUT_FORMATS:
        raise InvalidInputError(f"Unknown output format '{output_format}'. Valid options: {', '.join(OUTPUT_FORMATS)}.")
    # Validate media path
    media_path = Path(media_file)
    if not media_path.exists() or not media_path.is_file():
        raise InvalidInputError(f"Input file does not exist or is not a file: {media_file}")
    if not os.access(media_path, os.R_OK):
        raise InvalidInputError(f"Input file is not readable: {media_file}")
    # Validate output directory only if writing output
    if write_output:
        if output_dir is None:
            raise InvalidInputError("output_dir must be provided when write_output=True")
        _, out_dir = _validate_paths(media_file, str(output_dir))
    else:
        out_dir = None
    language = validate_language_code(language)
    effective_cpu_threads = _resolve_cpu_threads(cpu_threads)
    loaded_here = model is None
    whisper_device = device if loaded_here else getattr(getattr(model, "model", None), "device", "cpu")
    effective_diarization_device = (diarization_device or device) if enable_diarization else None
    gpu_requested = "cuda" in (whisper_device, effective_diarization_device)
    if loaded_here and device == "cuda" and not _whisper_gpu_available():
        logger.warning("No GPU that Whisper can use was found, transcribing on the CPU")
        # A GPU-only compute type would make the CPU model fail to load.
        whisper_device, compute_type = "cpu", DEFAULT_COMPUTE_TYPE
    if loaded_here and whisper_device == "cuda" and compute_type == "auto":
        compute_type = GPU_COMPUTE_TYPE
    if not quiet:
        _display_transcription_info(
            media_file, model_name, language, beam_size, compute_type, output_format,
            translate_to_english,
            # A caller-supplied model was built with its own thread count; ours is unused.
            cpu_threads=None if model is not None else effective_cpu_threads,
            gpu_status=_gpu_status(whisper_device, effective_diarization_device, gpu_requested),
        )
    
    # Perform speaker diarization if enabled
    speaker_boundaries = None
    diarization_result = None  # Store for potential dump
    if enable_diarization:
        if not quiet:
            logger.info("Performing speaker diarization...")
        try:
            from speaker_diarization import diarize_audio
            # Get HF token from environment if not provided
            token = hf_token or os.environ.get("HF_TOKEN")
            diarization_result = diarize_audio(
                media_file,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                token=token,
                device=effective_diarization_device,
            )
            speaker_boundaries = diarization_result['speaker_boundaries']
        except Exception as e:
            logger.warning(f"Speaker diarization failed: {e}. Continuing without speaker boundaries.")
            if not quiet:
                logger.info("Tip: For first-time use, provide --hf-token or set HF_TOKEN environment variable")
    # Load model if not provided
    if model is None:
        try:
            if not quiet:
                logger.info(f"Loading transcription model ({_whisper_display_name(model_name)})...")
            try:
                model = _load_model(model_name, whisper_device, compute_type, effective_cpu_threads)
            except Exception as e:
                if whisper_device != "cuda":
                    raise
                logger.warning(f"Could not load Whisper on the GPU: {e}. Using the CPU.")
                whisper_device = "cpu"
                model = _load_model(model_name, "cpu", DEFAULT_COMPUTE_TYPE, effective_cpu_threads)
        except Exception as e:
            raise ModelLoadError(f"Error loading faster-whisper model: {e}")
    def run_whisper(whisper_model):
        return _run_whisper(
            whisper_model, media_file, language, single_call=single_call, beam_size=beam_size,
            overlap_sec=overlap_sec, translate_to_english=translate_to_english,
            vad_filter=vad_filter, vad_speech_pad_ms=vad_speech_pad_ms, quiet=quiet,
        )

    try:
        all_text, all_segments, detected_language = run_whisper(model)
    except TranscriptionError as e:
        if not (loaded_here and whisper_device == "cuda"):
            raise
        logger.warning(f"{e}. This happened on the GPU, so transcription starts again on the CPU.")
        try:
            model = _load_model(model_name, "cpu", DEFAULT_COMPUTE_TYPE, effective_cpu_threads)
        except Exception as load_error:
            raise ModelLoadError(f"Error loading faster-whisper model: {load_error}")
        all_text, all_segments, detected_language = run_whisper(model)
    base_name = Path(media_file).stem
    if output_format in SUBTITLE_FORMATS:
        all_segments = sorted(all_segments, key=lambda d: d["start"]) if all_segments else []
        # Normalize subtitle cue timing to avoid lingering during silence
        original_ends = [seg["end"] for seg in all_segments]
        normalized_segments = _normalize_srt_cues(all_segments)
        # Compute normalization stats for logging
        trimmed_count = 0
        total_trim = 0.0
        max_trim = 0.0
        for before, after in zip(original_ends, normalized_segments):
            try:
                delta = float(before) - float(after["end"])
            except Exception:
                delta = 0.0
            if delta > 0.0005:
                trimmed_count += 1
                total_trim += max(0.0, delta)
                max_trim = max(max_trim, delta)
        all_segments = normalized_segments
        if not quiet:
            logger.info(
                f"{output_format.upper()} normalization: trimmed {trimmed_count}/{len(all_segments)} cues "
                f"(max trim {max_trim:.1f}s, total {total_trim:.1f}s)"
            )
        output_path: str | None = None
        if write_output and out_dir is not None:
            output_file = Path(out_dir) / f"{base_name}.{output_format}"
            writer = _write_vtt if output_format == "vtt" else _write_srt
            try:
                writer(all_segments, str(output_file))
            except Exception as e:
                raise OutputWriteError(f"Failed to write {output_format.upper()}: {e}")
            output_path = str(output_file)
        return {
            "segments": cast(list[SegmentDict], all_segments),
            "sentences": [],
            "detected_language": detected_language,
            "output_path": output_path,
            "num_segments": len(all_segments),
            "elapsed_secs": round(time.time() - _t0, 3),
            "diarization_result": diarization_result,
            "whisper_boundaries": None,
            "merged_boundaries": None,
        }
    else:
        if not quiet:
            logger.info("Restoring punctuation...")
        lang_for_punctuation = 'en' if translate_to_english else (detected_language if language is None else language)
        if not quiet and lang_for_punctuation and not is_tailored(lang_for_punctuation):
            _log_generic_language_notice(lang_for_punctuation)
        
        # Extract Whisper boundaries for debugging
        from punctuation_restorer import _extract_segment_boundaries
        whisper_boundaries_for_dump = _extract_segment_boundaries(all_text, all_segments) if all_segments else None

        # Compute merged boundaries for debugging
        # Note: Both whisper_boundaries and speaker boundaries are converted to character positions
        # before merging (same as in _assemble_sentences)
        merged_boundaries_for_dump = whisper_boundaries_for_dump
        if speaker_boundaries and all_segments:
            speaker_char_positions = _convert_speaker_timestamps_to_char_positions(
                speaker_boundaries, all_segments, all_text
            )
            if speaker_char_positions:
                merged_boundaries_for_dump = sorted(set((whisper_boundaries_for_dump or []) + speaker_char_positions))
            elif whisper_boundaries_for_dump:
                merged_boundaries_for_dump = whisper_boundaries_for_dump
        
        # Extract speaker segments if diarization was performed
        speaker_segments_list = None
        if diarization_result:
            speaker_segments_list = diarization_result['segments']
        
        sentences, merge_metadata = _assemble_sentences(all_text, all_segments, lang_for_punctuation, quiet, speaker_segments=cast(list[dict], speaker_segments_list))
        all_segments = sorted(all_segments, key=lambda d: d["start"]) if all_segments else []

        output_path_txt: str | None = None
        if write_output and out_dir is not None:
            output_file = Path(out_dir) / f"{base_name}.txt"
            try:
                # v0.4.0: No longer need skip_resplit - SentenceSplitter handles all boundaries
                _write_txt(sentences, str(output_file), language=lang_for_punctuation)
            except Exception as e:
                raise OutputWriteError(f"Failed to write TXT: {e}")
            output_path_txt = str(output_file)
            
            # v0.5.0: Write merge metadata dump if requested
            if dump_merge_metadata and merge_metadata:
                merge_dump_file = Path(out_dir) / f"{base_name}_merges.txt"
                try:
                    _write_merge_metadata_dump(merge_metadata, str(merge_dump_file))
                    if not quiet:
                        logger.info(f"Merge metadata dump written to: {merge_dump_file}")
                except Exception as e:
                    logger.warning(f"Failed to write merge metadata dump: {e}")
        return {
            "segments": cast(list[SegmentDict], all_segments),
            "sentences": sentences,
            "detected_language": detected_language,
            "output_path": output_path_txt,
            "num_segments": len(all_segments),
            "elapsed_secs": round(time.time() - _t0, 3),
            "diarization_result": diarization_result,
            "whisper_boundaries": whisper_boundaries_for_dump,
            "merged_boundaries": merged_boundaries_for_dump,
        }

def _cleanup_chunks(media_file):
    media_dir = Path(media_file).resolve().parent
    for p in media_dir.glob("*_chunk_*.wav"):
        try:
            p.unlink(); logger.info(f"Removed leftover chunk file: {p}")
        except Exception as e:
            logger.warning(f"Error removing chunk file {p}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Transcribe audio/video to sentences (TXT) or subtitles (SRT/VTT).")
    parser.add_argument("media_file", help="Path to the media file to transcribe")
    parser.add_argument("--output_dir", required=True, help="Directory where output will be written")
    parser.add_argument("--language", default="auto", help="Language code (e.g., en, es, fr, pt). Use 'auto' for auto-detect")
    parser.add_argument(
        "--model",
        dest="model_name",
        choices=ALLOWED_MODEL_NAMES,
        default=None,
        help=f"Whisper model to use (default: {DEFAULT_MODEL_NAME})",
    )
    parser.add_argument("--output_format", choices=OUTPUT_FORMATS, default="txt", help="Output format (txt, srt or vtt)")
    parser.add_argument("--single", action="store_true", help="Transcribe the entire file in a single call (no manual chunking)")
    parser.add_argument("--translate", action="store_true", help="Translate output to English (sets Whisper task=translate)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=DEFAULT_DEVICE, help="Device for transcription and speaker diarization (default: cpu). Experimental: 'cuda' uses the GPU, including AMD GPUs in the ROCm image")
    parser.add_argument("--compute-type", dest="compute_type", default=DEFAULT_COMPUTE_TYPE, choices=["auto", "int8", "int8_float16", "int8_float32", "float16", "float32"], help="faster-whisper compute type")
    parser.add_argument("--beam-size", dest="beam_size", type=int, default=DEFAULT_BEAM_SIZE, help="Beam size for decoding (default: 3)")
    parser.add_argument("--cpu-threads", dest="cpu_threads", type=_positive_int, default=None, help="CPU threads for Whisper/CTranslate2 (default: auto-detect; OMP_NUM_THREADS is honored when set)")
    # VAD controls
    parser.add_argument("--no-vad", dest="vad_filter", action="store_false", help="Disable VAD filtering (default: enabled)")
    parser.add_argument("--vad-speech-pad-ms", dest="vad_speech_pad_ms", type=int, default=DEFAULT_VAD_SPEECH_PAD_MS, help="Padding (ms) around detected speech when VAD is enabled")
    parser.add_argument("--dump-raw", dest="dump_raw", action="store_true", help="Also write raw Whisper output for debugging (filename_raw.txt)")
    parser.add_argument("--dump-diarization", dest="dump_diarization", action="store_true", help="Write speaker diarization debug dump (filename_diarization.txt)")
    parser.add_argument("--dump-merge-metadata", dest="dump_merge_metadata", action="store_true", help="Write sentence merge metadata for debugging (filename_merges.txt)")
    # Speaker diarization controls
    parser.add_argument("--enable-diarization", dest="enable_diarization", action="store_true", help="Enable speaker diarization for improved sentence boundaries")
    parser.add_argument("--min-speakers", dest="min_speakers", type=int, default=None, help="Minimum number of speakers (optional, auto-detect if not specified)")
    parser.add_argument("--max-speakers", dest="max_speakers", type=int, default=None, help="Maximum number of speakers (optional, auto-detect if not specified)")
    parser.add_argument("--hf-token", dest="hf_token", default=None, help="Hugging Face token for pyannote models (required for first-time download)")
    parser.add_argument("--diarization-device", dest="diarization_device", choices=["cpu", "cuda"], default=None, help="Device for speaker diarization only (default: same as --device)")
    vg = parser.add_mutually_exclusive_group(); vg.add_argument("--quiet", action="store_true", help="Reduce log output"); vg.add_argument("--verbose", action="store_true", help="Verbose log output (default)"); vg.add_argument("--debug", action="store_true", help="Debug log output (shows detailed sentence splitting decisions)"); parser.set_defaults(verbose=True)
    # Defaults for VAD
    parser.set_defaults(vad_filter=DEFAULT_VAD_FILTER)
    args = parser.parse_args()
    quiet = args.quiet or (not args.verbose and not args.debug)
    # Configure logging
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    logger.handlers.clear()
    logger.addHandler(handler)
    
    # Set level for all podscripter loggers
    if args.debug:
        log_level = logging.DEBUG
    elif quiet:
        log_level = logging.ERROR
    else:
        log_level = logging.INFO
    
    logger.setLevel(log_level)
    # Also set level on child loggers
    for logger_name in ['podscripter.splitter', 'podscripter.formatter']:
        logging.getLogger(logger_name).setLevel(log_level)
    language_arg = args.language.strip().lower() if args.language else "auto"
    try:
        language: str | None = None if language_arg in ("auto", "") else validate_language_code(language_arg)
    except InvalidInputError as e:
        logger.error(str(e)); sys.exit(2)
    # Determine model precedence: CLI > env var > default
    env_model = (os.environ.get("WHISPER_MODEL") or "").strip()
    effective_model_name = None
    if args.model_name is not None:
        effective_model_name = args.model_name
    elif env_model:
        if env_model in ALLOWED_MODEL_NAMES:
            effective_model_name = env_model
        else:
            logger.warning(
                f"Ignoring invalid WHISPER_MODEL='{env_model}'. Valid options: {', '.join(ALLOWED_MODEL_NAMES)}."
            )
            effective_model_name = DEFAULT_MODEL_NAME
    else:
        effective_model_name = DEFAULT_MODEL_NAME
    start_time = time.time(); _cleanup_chunks(args.media_file)
    try:
        result = _transcribe_with_sentences(
            args.media_file,
            args.output_dir,
            language,
            args.output_format,
            single_call=args.single,
            translate_to_english=args.translate,
            model_name=effective_model_name,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            cpu_threads=args.cpu_threads,
            quiet=quiet,
            vad_filter=args.vad_filter,
            vad_speech_pad_ms=args.vad_speech_pad_ms,
            write_output=True,
            enable_diarization=args.enable_diarization,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            hf_token=args.hf_token,
            diarization_device=args.diarization_device,
            dump_merge_metadata=args.dump_merge_metadata,
        )
        if not quiet and result.get("detected_language"):
            logger.info(f"Detected language: {result['detected_language']}")
        logger.info(f"Wrote: {result['output_path']}")
        
        # Write raw output if requested
        if args.dump_raw:
            base_name = Path(args.media_file).stem
            raw_output_file = Path(args.output_dir) / f"{base_name}_raw.txt"
            task = "translate" if args.translate else "transcribe"
            try:
                # detected_language is only set for auto-detect; fall back to the explicit code.
                _write_raw(result['segments'], str(raw_output_file), result.get('detected_language') or language, task)
                logger.info(f"Raw output written to: {raw_output_file}")
            except Exception as e:
                logger.error(f"Failed to write raw output: {e}")
        
        # Write diarization dump if requested
        if args.dump_diarization:
            diarization_result_dump = result.get('diarization_result')
            if diarization_result_dump:
                base_name = Path(args.media_file).stem
                diarization_output_file = Path(args.output_dir) / f"{base_name}_diarization.txt"
                try:
                    from speaker_diarization import write_diarization_dump
                    write_diarization_dump(
                        diarization_result_dump,
                        str(diarization_output_file),
                        merged_boundaries=result.get('merged_boundaries'),
                        whisper_boundaries=result.get('whisper_boundaries'),
                    )
                    logger.info(f"Diarization dump written to: {diarization_output_file}")
                except Exception as e:
                    logger.error(f"Failed to write diarization dump: {e}")
            else:
                logger.warning("--dump-diarization requested but diarization was not enabled. Use --enable-diarization to enable.")
        
        if not quiet:
            elapsed = time.time() - start_time; minutes = int(elapsed // 60); seconds = int(elapsed % 60)
            logger.info(f"Script completed in {minutes} minutes and {seconds} seconds.")
    except InvalidInputError as e:
        logger.error(str(e)); sys.exit(2)
    except ModelLoadError as e:
        logger.error(str(e)); sys.exit(3)
    except TranscriptionError as e:
        logger.error(str(e)); sys.exit(4)
    except OutputWriteError as e:
        logger.error(str(e)); sys.exit(5)
    except Exception as e:
        if not quiet:
            logger.error(f"Unexpected error: {e}")
        else:
            logger.error("Unexpected error. Run with --verbose for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()

