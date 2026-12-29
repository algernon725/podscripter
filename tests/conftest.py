import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from sentence_splitter import SentenceSplitter


def transcript(text, language, tmp_path, *, segments=None, speaker_segments=None, paragraphs=False):
    """Run text through the real TXT path and return the transcript, whitespace-collapsed.

    This is what users get: _assemble_sentences() -> _write_txt(). Use it for
    output assertions, not restore_punctuation()[0], which is never written (#22).

    segments: Whisper segments ('start', 'end', 'text'); default one 0-5 s segment
    holding all of text. speaker_segments: diarization segments ('start', 'end',
    'speaker'). paragraphs=True returns the list of paragraphs instead.
    """
    from podscripter import _assemble_sentences, _write_txt

    if segments is None:
        segments = [{'start': 0.0, 'end': 5.0, 'text': text}]
    sentences, _ = _assemble_sentences(
        text, segments, language, True, speaker_segments=speaker_segments
    )
    out = tmp_path / 'transcript.txt'
    _write_txt(sentences, str(out), language=language)
    content = out.read_text(encoding='utf-8')
    if paragraphs:
        return [' '.join(p.split()) for p in content.split('\n\n') if p.strip()]
    return ' '.join(content.split())


class MockConfig:
    """Shared mock config for tests that need SentenceSplitter without full language config."""
    def __init__(self, **overrides):
        self.thresholds = {
            'min_total_words_no_split': 25,
            'min_chunk_before_split': 20,
            'min_chunk_semantic_break': 42,
            'min_words_whisper_break': 10,
            'semantic_whisper_lookahead': 8,
        }
        self.thresholds.update(overrides)


@pytest.fixture
def mock_config():
    """Fixture providing a MockConfig instance. Pass overrides via request.param."""
    return MockConfig()


@pytest.fixture
def es_splitter(mock_config):
    """Spanish SentenceSplitter with mock config."""
    return SentenceSplitter('es', mock_config)


@pytest.fixture
def en_splitter(mock_config):
    """English SentenceSplitter with mock config."""
    return SentenceSplitter('en', mock_config)


@pytest.fixture
def de_splitter(mock_config):
    """German SentenceSplitter with mock config."""
    return SentenceSplitter('de', mock_config)


@pytest.fixture
def fr_splitter(mock_config):
    """French SentenceSplitter with mock config."""
    return SentenceSplitter('fr', mock_config)


@pytest.fixture
def pt_splitter(mock_config):
    """Portuguese SentenceSplitter with mock config."""
    return SentenceSplitter('pt', mock_config)
