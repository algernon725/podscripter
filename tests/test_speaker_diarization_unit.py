#!/usr/bin/env python3
"""
Unit tests for speaker diarization utilities.

Tests the core functions of speaker_diarization.py without requiring
actual audio files or models.
"""

import unittest

import pytest

from speaker_diarization import (
    _extract_speaker_boundaries,
    SpeakerSegment,
    MIN_SPEAKER_SEGMENT_SEC,
)

pytestmark = pytest.mark.core


class TestExtractSpeakerBoundaries(unittest.TestCase):
    """Test extraction of speaker boundaries from segments."""
    
    def test_empty_segments(self):
        """Empty segments should return empty boundaries."""
        boundaries, details = _extract_speaker_boundaries([])
        self.assertEqual(boundaries, [])
    
    def test_single_segment(self):
        """Single segment should have no boundaries."""
        segments: list[SpeakerSegment] = [
            {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"}
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [])
    
    def test_same_speaker_no_boundary(self):
        """Segments with same speaker should not create boundaries."""
        segments: list[SpeakerSegment] = [
            {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
            {"start": 10.0, "end": 20.0, "speaker": "SPEAKER_00"},
            {"start": 20.0, "end": 30.0, "speaker": "SPEAKER_00"}
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [])
    
    def test_speaker_change_creates_boundary(self):
        """Speaker change should create boundary at end of first segment."""
        segments: list[SpeakerSegment] = [
            {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
            {"start": 10.0, "end": 20.0, "speaker": "SPEAKER_01"}
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [10.0])
    
    def test_multiple_speaker_changes(self):
        """Multiple speaker changes should create multiple boundaries."""
        segments: list[SpeakerSegment] = [
            {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
            {"start": 10.0, "end": 15.0, "speaker": "SPEAKER_01"},
            {"start": 15.0, "end": 25.0, "speaker": "SPEAKER_00"},
            {"start": 25.0, "end": 35.0, "speaker": "SPEAKER_02"}
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [10.0, 15.0, 25.0])
    
    def test_short_segments_filtered(self):
        """Very short segments (< MIN_SPEAKER_SEGMENT_SEC=0.5s) should be filtered."""
        segments: list[SpeakerSegment] = [
            {"start": 0.0, "end": 0.3, "speaker": "SPEAKER_00"},  # Too short (0.3s < 0.5s)
            {"start": 0.3, "end": 4.0, "speaker": "SPEAKER_01"},  # Long enough (3.7s)
            {"start": 4.0, "end": 4.4, "speaker": "SPEAKER_00"}   # Too short (0.4s < 0.5s)
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [4.0])
    
    def test_unsorted_segments(self):
        """Unsorted segments should be sorted before processing."""
        segments: list[SpeakerSegment] = [
            {"start": 20.0, "end": 30.0, "speaker": "SPEAKER_01"},
            {"start": 0.0, "end": 10.0, "speaker": "SPEAKER_00"},
            {"start": 10.0, "end": 20.0, "speaker": "SPEAKER_01"}
        ]
        boundaries, details = _extract_speaker_boundaries(segments)
        self.assertEqual(boundaries, [10.0])
