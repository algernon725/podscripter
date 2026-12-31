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
Speaker diarization utilities for podscripter.

Detects speaker changes in audio and provides speaker boundaries
as hints for sentence splitting.
"""

from typing import TypedDict, Optional
import logging
import warnings
from pathlib import Path

# Suppress pyannote pooling warning when processing very short audio segments
# This occurs when std() is called on tensors with only 1 sample (degrees of freedom = 0)
# It's a harmless numerical edge case that doesn't affect output quality
warnings.filterwarnings(
    "ignore",
    message=r"std\(\): degrees of freedom is <= 0",
    category=UserWarning,
)

logger = logging.getLogger("podscripter")

# Default settings
DEFAULT_DIARIZATION_DEVICE = "cpu"
DIARIZATION_MODEL_ID = "pyannote/speaker-diarization-community-1"
DIARIZATION_SAMPLE_RATE = 16000  # pyannote's model rate, so the pipeline never resamples
MIN_SPEAKER_SEGMENT_SEC = 0.5  # Ignore very short speaker segments (< 0.5s likely noise)


class SpeakerSegment(TypedDict):
    """A segment of audio attributed to a single speaker."""
    start: float
    end: float
    speaker: str


class DiarizationResult(TypedDict):
    """Result of speaker diarization."""
    segments: list[SpeakerSegment]
    num_speakers: int
    speaker_boundaries: list[float]  # Speaker change timestamps
    filtered_boundaries: list["BoundaryInfo"]  # Detailed info about filtered boundaries
    device: str  # Device that produced the result ("cpu" after a GPU fallback)


class DiarizationError(Exception):
    """Raised when speaker diarization fails."""
    pass


def _share_repeated_audio(embedding_model) -> None:
    """
    Run the speaker embedding model once per audio window instead of once per speaker.

    pyannote 4.0.4 sends each 10 s window to the model once for every possible speaker
    (three times): the same audio with a different speaker mask. Only the last, cheap step
    uses the mask, so the repeats are the bulk of diarization's CPU time. Repeats are always
    next to each other in a batch, so comparing neighbors finds them.

    Args:
        embedding_model: pyannote's WeSpeaker model; its `forward` is replaced in place
    """
    original_forward = embedding_model.forward

    def forward(waveforms, weights=None):
        import torch

        if weights is None:
            return original_forward(waveforms)
        unique = [0]  # rows whose audio differs from the row before
        source = [0]  # for each row, its position in `unique`
        for row in range(1, len(waveforms)):
            if not torch.equal(waveforms[row], waveforms[row - 1]):
                unique.append(row)
            source.append(len(unique) - 1)
        frames = embedding_model.forward_frames(waveforms[unique])
        return embedding_model.forward_embedding(frames[source], weights=weights)

    embedding_model.forward = forward


def _load_pipeline(token: Optional[str]):
    """Load the pre-trained pyannote pipeline (pyannote.audio 4.x, community-1) on the CPU."""
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL_ID, token=token)
    if pipeline is None:
        raise DiarizationError(
            "Failed to load diarization pipeline "
            f"'{DIARIZATION_MODEL_ID}' (check token/model access)"
        )
    # Private attribute: re-check when changing the pyannote.audio==4.0.4 pin.
    _share_repeated_audio(pipeline._embedding.model_)
    return pipeline


def _move_pipeline_to_gpu(pipeline) -> None:
    """
    Move the pipeline to the GPU, except for the segmentation model on AMD.

    PyTorch's ROCm builds also call the GPU "cuda". There, pyannote's segmentation LSTM
    can fail to compile (pyannote-audio #1995). Segmentation is about 2% of the CPU run
    time and speaker embeddings nearly all the rest, so it stays on the CPU.
    """
    import torch

    pipeline.to(torch.device("cuda"))
    if torch.version.hip:
        # Private attribute: re-check when changing the pyannote.audio==4.0.4 pin.
        pipeline._segmentation.to(torch.device("cpu"))


def diarize_audio(
    media_file: str,
    *,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    token: Optional[str] = None,
    device: str = DEFAULT_DIARIZATION_DEVICE,
) -> DiarizationResult:
    """
    Perform speaker diarization on an audio file.
    
    Args:
        media_file: Path to the audio/video file
        min_speakers: Minimum number of speakers (None for auto-detect)
        max_speakers: Maximum number of speakers (None for auto-detect)
        token: Hugging Face token for model access
        device: Device to run on ("cpu" or "cuda"; "cuda" also means an AMD GPU when
            PyTorch is a ROCm build). A GPU that is missing or fails falls back to the CPU.
    
    Returns:
        DiarizationResult with segments, speaker count, boundaries, and the device used
        
    Raises:
        DiarizationError: If diarization fails
    """
    try:
        import pyannote.audio  # noqa: F401
    except ImportError as e:
        raise DiarizationError(
            "pyannote.audio not installed. Install with: pip install pyannote.audio"
        ) from e
    
    media_path = Path(media_file)
    if not media_path.exists() or not media_path.is_file():
        raise DiarizationError(f"Media file not found: {media_file}")
    
    try:
        import torch

        logger.info(f"Loading speaker diarization model ({DIARIZATION_MODEL_ID})...")
        pipeline = _load_pipeline(token)

        use_gpu = device == "cuda"
        if use_gpu and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, using CPU")
            use_gpu = False
        
        # Configure speaker count if specified
        params = {}
        if min_speakers is not None:
            params["min_speakers"] = min_speakers
        if max_speakers is not None:
            params["max_speakers"] = max_speakers
        
        # Pre-decode with PyAV, the same decoder faster-whisper uses for
        # transcription, and pass pyannote an in-memory waveform. This bypasses
        # torchcodec's chunked MP3 decoding (sample-count mismatches at lossy
        # frame boundaries) and handles video containers (MP4, etc.).
        from faster_whisper.audio import decode_audio
        audio = decode_audio(str(media_file), sampling_rate=DIARIZATION_SAMPLE_RATE)
        audio_input = {
            "waveform": torch.from_numpy(audio).unsqueeze(0),  # (channel, time)
            "sample_rate": DIARIZATION_SAMPLE_RATE,
        }
        
        # Run diarization
        logger.info(
            f"Running speaker diarization on {media_path.name} "
            f"(device: {'GPU' if use_gpu else 'CPU'})..."
        )
        if use_gpu:
            try:
                _move_pipeline_to_gpu(pipeline)
                output = pipeline(audio_input, **params)
            except Exception as e:
                logger.warning(f"Speaker diarization failed on the GPU: {e}. Retrying on the CPU.")
                use_gpu = False
                # Reload: after a GPU error the weights may be stuck on the GPU.
                pipeline = _load_pipeline(token)
                output = pipeline(audio_input, **params)
        else:
            output = pipeline(audio_input, **params)
        used_device = "cuda" if use_gpu else "cpu"
        
        # pyannote 4.x returns an object with .speaker_diarization attribute
        diarization = output.speaker_diarization
        
        # Extract segments
        segments: list[SpeakerSegment] = []
        speakers = set()
        
        for turn, speaker in diarization:
            segments.append({
                "start": float(turn.start),
                "end": float(turn.end),
                "speaker": str(speaker)
            })
            speakers.add(str(speaker))
        
        if not segments:
            logger.warning("No speakers detected in diarization")
            return {
                "segments": [],
                "num_speakers": 0,
                "speaker_boundaries": [],
                "filtered_boundaries": [],
                "device": used_device,
            }
        
        # Extract speaker boundaries (where speakers change)
        boundaries, boundary_details = _extract_speaker_boundaries(segments)
        
        logger.info(f"Detected {len(speakers)} unique speakers with {len(boundaries)} speaker changes")
        
        return {
            "segments": segments,
            "num_speakers": len(speakers),
            "speaker_boundaries": boundaries,
            "filtered_boundaries": boundary_details,
            "device": used_device,
        }
        
    except Exception as e:
        raise DiarizationError(f"Speaker diarization failed: {e}") from e


class BoundaryInfo(TypedDict):
    """Detailed info about a potential speaker boundary."""
    timestamp: float
    from_speaker: str
    to_speaker: str
    segment_duration: float
    included: bool
    reason: str


def _extract_speaker_boundaries(segments: list[SpeakerSegment]) -> tuple[list[float], list[BoundaryInfo]]:
    """
    Extract speaker change timestamps from speaker segments.
    
    A speaker boundary occurs at the end of a segment when the next
    segment has a different speaker.
    
    Args:
        segments: List of speaker segments
        
    Returns:
        Tuple of:
        - List of timestamps where speakers change (filtered)
        - List of BoundaryInfo with details about all potential boundaries
    """
    if not segments:
        return [], []
    
    boundaries = []
    boundary_details: list[BoundaryInfo] = []
    
    # Sort segments by start time to ensure proper ordering
    sorted_segments = sorted(segments, key=lambda s: s["start"])
    
    for i in range(len(sorted_segments) - 1):
        current = sorted_segments[i]
        next_seg = sorted_segments[i + 1]
        
        # Check if speaker changes
        if current["speaker"] != next_seg["speaker"]:
            # Use the end of the current segment as the boundary
            boundary_time = current["end"]
            
            # Only add if segment is long enough (filter out very short segments)
            segment_duration = current["end"] - current["start"]
            included = segment_duration >= MIN_SPEAKER_SEGMENT_SEC
            
            reason = "included" if included else f"segment too short ({segment_duration:.2f}s < {MIN_SPEAKER_SEGMENT_SEC}s)"
            
            boundary_details.append({
                "timestamp": boundary_time,
                "from_speaker": current["speaker"],
                "to_speaker": next_seg["speaker"],
                "segment_duration": segment_duration,
                "included": included,
                "reason": reason,
            })
            
            if included:
                boundaries.append(boundary_time)
    
    return boundaries, boundary_details


def write_diarization_dump(
    diarization_result: DiarizationResult,
    output_file: str,
    merged_boundaries: list[int] | None = None,
    whisper_boundaries: list[int] | None = None,
) -> None:
    """
    Write diarization data to a file for debugging purposes.
    
    Args:
        diarization_result: Result from diarize_audio()
        output_file: Path to write the dump file
        merged_boundaries: Optional merged boundaries (speaker + Whisper)
        whisper_boundaries: Optional Whisper segment boundaries
    """
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("SPEAKER DIARIZATION DEBUG DUMP\n")
        f.write("=" * 60 + "\n\n")
        
        # Summary
        f.write("SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Number of speakers detected: {diarization_result['num_speakers']}\n")
        f.write(f"Total speaker segments: {len(diarization_result['segments'])}\n")
        f.write(f"Speaker boundaries used: {len(diarization_result['speaker_boundaries'])}\n")
        f.write(f"Min segment duration for boundary: {MIN_SPEAKER_SEGMENT_SEC}s\n")
        f.write("\n")
        
        # All raw speaker segments
        f.write("RAW SPEAKER SEGMENTS (from pyannote)\n")
        f.write("-" * 40 + "\n")
        for i, seg in enumerate(diarization_result['segments'], 1):
            duration = seg['end'] - seg['start']
            f.write(f"{i:3d}. [{seg['start']:7.2f}s - {seg['end']:7.2f}s] "
                   f"({duration:5.2f}s) {seg['speaker']}\n")
        f.write("\n")
        
        # Boundary analysis
        f.write("SPEAKER BOUNDARY ANALYSIS\n")
        f.write("-" * 40 + "\n")
        f.write("(Speaker changes and whether they were used for sentence splitting)\n\n")
        
        filtered = diarization_result.get('filtered_boundaries', [])
        if filtered:
            for i, b in enumerate(filtered, 1):
                status = "✓ INCLUDED" if b['included'] else "✗ FILTERED"
                f.write(f"{i:3d}. {b['timestamp']:7.2f}s: {b['from_speaker']} → {b['to_speaker']}\n")
                f.write(f"     Segment duration: {b['segment_duration']:.2f}s\n")
                f.write(f"     Status: {status}\n")
                if not b['included']:
                    f.write(f"     Reason: {b['reason']}\n")
                f.write("\n")
        else:
            f.write("No speaker changes detected.\n\n")
        
        # Final speaker boundaries used
        f.write("FINAL SPEAKER BOUNDARIES (used for sentence splitting)\n")
        f.write("-" * 40 + "\n")
        if diarization_result['speaker_boundaries']:
            for i, ts in enumerate(diarization_result['speaker_boundaries'], 1):
                f.write(f"{i:3d}. {ts:7.2f}s\n")
        else:
            f.write("No speaker boundaries passed filtering.\n")
        f.write("\n")
        
        # Whisper boundaries if provided
        if whisper_boundaries is not None:
            f.write("WHISPER SEGMENT BOUNDARIES\n")
            f.write("-" * 40 + "\n")
            for i, ts in enumerate(whisper_boundaries, 1):
                f.write(f"{i:3d}. {ts:7.2f}s\n")
            f.write("\n")
        
        # Merged boundaries if provided
        if merged_boundaries is not None:
            f.write("MERGED BOUNDARIES (speaker + Whisper, deduplicated)\n")
            f.write("-" * 40 + "\n")
            for i, ts in enumerate(merged_boundaries, 1):
                # Indicate source
                is_speaker = any(abs(ts - sb) < 0.01 for sb in diarization_result['speaker_boundaries'])
                is_whisper = whisper_boundaries and any(abs(ts - wb) < 0.01 for wb in whisper_boundaries)
                source = []
                if is_speaker:
                    source.append("speaker")
                if is_whisper:
                    source.append("whisper")
                source_str = " (" + "+".join(source) + ")" if source else ""
                f.write(f"{i:3d}. {ts:7.2f}s{source_str}\n")
            f.write("\n")
        
        f.write("=" * 60 + "\n")
        f.write("END OF DIARIZATION DUMP\n")
        f.write("=" * 60 + "\n")
