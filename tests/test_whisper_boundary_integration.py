"""
Test Whisper boundary integration in sentence splitting.

This test validates that Whisper segment boundaries are used as hints
for sentence breaks while still respecting grammatical rules.
"""
from conftest import transcript
from punctuation_restorer import (
    _extract_segment_boundaries,
    _char_positions_to_word_indices,
    _violates_grammatical_rules,
)
import pytest

pytestmark = pytest.mark.core


def test_extract_segment_boundaries():
    """Test that segment boundaries are correctly extracted from Whisper segments."""
    segments = [
        {'text': 'Hello world', 'start': 0.0, 'end': 2.0},
        {'text': 'This is a test', 'start': 2.0, 'end': 4.0},
        {'text': 'Another segment', 'start': 4.0, 'end': 6.0}
    ]
    text = "Hello world This is a test Another segment"

    boundaries = _extract_segment_boundaries(text, segments)

    assert len(boundaries) == 3, f"Expected 3 boundaries, got {len(boundaries)}: {boundaries}"
    assert boundaries[0] == 11, f"Expected boundary[0]=11, got {boundaries[0]}"
    assert boundaries[1] == 26, f"Expected boundary[1]=26, got {boundaries[1]}"
    assert boundaries[2] == 42, f"Expected boundary[2]=42, got {boundaries[2]}"


def test_char_positions_to_word_indices():
    """Test conversion of character positions to word indices."""
    text = "Hello world this is a test sentence"
    char_positions = [11, 26]

    word_indices = _char_positions_to_word_indices(text, char_positions)

    assert 1 in word_indices, f"Expected word index 1 in {word_indices}"
    assert 5 in word_indices, f"Expected word index 5 in {word_indices}"


def test_violates_grammatical_rules_conjunctions():
    """Test that coordinating conjunctions are flagged as violations."""
    assert _violates_grammatical_rules("y", "entonces", "es") is True
    assert _violates_grammatical_rules("pero", "yo", "es") is True

    assert _violates_grammatical_rules("and", "then", "en") is True
    assert _violates_grammatical_rules("but", "I", "en") is True

    assert _violates_grammatical_rules("et", "alors", "fr") is True
    assert _violates_grammatical_rules("mais", "je", "fr") is True

    assert _violates_grammatical_rules("und", "dann", "de") is True
    assert _violates_grammatical_rules("aber", "ich", "de") is True


def test_violates_grammatical_rules_prepositions():
    """Test that prepositions are flagged as violations."""
    assert _violates_grammatical_rules("a", "la", "es") is True
    assert _violates_grammatical_rules("de", "los", "es") is True
    assert _violates_grammatical_rules("en", "casa", "es") is True

    assert _violates_grammatical_rules("to", "the", "en") is True
    assert _violates_grammatical_rules("at", "home", "en") is True
    assert _violates_grammatical_rules("from", "here", "en") is True

    assert _violates_grammatical_rules("à", "la", "fr") is True
    assert _violates_grammatical_rules("de", "Paris", "fr") is True

    assert _violates_grammatical_rules("zu", "Hause", "de") is True
    assert _violates_grammatical_rules("von", "dort", "de") is True


def test_violates_grammatical_rules_continuative_verbs():
    """Test that continuative/auxiliary verbs are flagged as violations."""
    assert _violates_grammatical_rules("estaba", "trabajando", "es") is True
    assert _violates_grammatical_rules("era", "muy", "es") is True
    assert _violates_grammatical_rules("había", "estado", "es") is True

    assert _violates_grammatical_rules("was", "working", "en") is True
    assert _violates_grammatical_rules("had", "been", "en") is True

    assert _violates_grammatical_rules("était", "en", "fr") is True
    assert _violates_grammatical_rules("avait", "été", "fr") is True

    assert _violates_grammatical_rules("war", "gewesen", "de") is True
    assert _violates_grammatical_rules("hatte", "gemacht", "de") is True


def test_violates_grammatical_rules_valid_breaks():
    """Test that valid sentence endings are not flagged."""
    assert _violates_grammatical_rules("casa", "Y", "es") is False
    assert _violates_grammatical_rules("tarde", "Entonces", "es") is False

    assert _violates_grammatical_rules("today", "Then", "en") is False
    assert _violates_grammatical_rules("home", "After", "en") is False

    assert _violates_grammatical_rules("maison", "Alors", "fr") is False

    assert _violates_grammatical_rules("Haus", "Dann", "de") is False


# Whisper edges only count in texts over 25 words (30 in es and pt) with at least 10
# words before the edge (min_total_words_no_split, min_words_whisper_break).

def _segments(first, second):
    return [
        {'start': 0.0, 'end': 5.0, 'text': first},
        {'start': 5.0, 'end': 10.0, 'text': second},
    ]


@pytest.mark.parametrize('language,first,second', [
    ('en', 'Last summer we travelled across the whole country with our two children',
     'Everyone in the family still remembers the little house near the lake where we stayed'),
    ('es', 'El verano pasado viajamos por todo el país con nuestros dos hijos',
     'Todos en la familia recuerdan todavía la casa pequeña cerca del lago donde dormimos aquella primera semana de agosto'),
    ('fr', "L'été dernier nous avons traversé tout le pays avec nos deux enfants",
     'Toute la famille se souvient encore de la petite maison près du lac où nous dormions'),
    ('de', 'Letzten Sommer sind wir mit unseren zwei Kindern durch das ganze Land gereist',
     'Alle in der Familie erinnern sich noch gut an das kleine Haus direkt am See'),
], ids=['en', 'es', 'fr', 'de'])
def test_whisper_edge_splits_unpunctuated_sentences(language, first, second, tmp_path):
    """The edge is the only hint: the same text without it stays one sentence."""
    text = f'{first} {second}'
    assert transcript(text, language, tmp_path, segments=_segments(first, second), paragraphs=True) == [
        f'{first}.', f'{second}.'
    ]
    assert len(transcript(text, language, tmp_path, paragraphs=True)) == 1


@pytest.mark.parametrize('language,first,second', [
    ('en', 'Last summer we travelled across the whole country with our two children and',
     'Everyone in the family still remembers the little house near the lake where we stayed'),
    ('es', 'El verano pasado viajamos por todo el país con nuestros dos hijos a',
     'Santander para conocer por fin la casa pequeña cerca del lago donde dormían mis abuelos en pleno agosto'),
], ids=['conjunction', 'preposition'])
def test_whisper_edge_after_connecting_word_ignored(language, first, second, tmp_path):
    """The second segment is capitalized, so only the grammar rule prevents the split."""
    text = f'{first} {second}'
    assert transcript(text, language, tmp_path, segments=_segments(first, second), paragraphs=True) == [
        f'{text}.'
    ]
