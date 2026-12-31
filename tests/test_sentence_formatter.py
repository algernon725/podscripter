#!/usr/bin/env python3
"""
Unit tests for SentenceFormatter class.

Tests cover:
- Domain merge operations with natural language guards
- Decimal merge operations
- Emphatic word merges (ES/FR/DE)
- Speaker boundary enforcement (never merge different speakers)
- Non-diarization backward compatibility
- Merge provenance tracking
"""

import pytest

from conftest import transcript
from sentence_formatter import SentenceFormatter, MergeMetadata
from sentence_splitter import Sentence

pytestmark = pytest.mark.core


def _texts(result):
    """Extract plain text strings from a list of Sentence objects or strings."""
    return [s.text if isinstance(s, Sentence) else s for s in result]


def test_formatter_works_without_speaker_segments():
    """
    CRITICAL: Verify backward compatibility when speaker_segments=None.

    This test ensures that SentenceFormatter works identically to the old
    behavior when no speaker data is provided (non-diarization mode).
    """
    sentences = ["Visit google.", "Com for search", "No.", "No.", "No.", "99.", "9% accuracy"]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert any("google.com" in s for s in result), f"Expected domain merge in: {result}"
    assert any("No, no, no" in s for s in result), f"Expected emphatic merge in: {result}"
    assert any("99.9%" in s for s in result), f"Expected decimal merge in: {result}"
    assert len(metadata) > 0, "Expected merge metadata"

    for merge in metadata:
        assert merge.speaker1 is None, f"Expected None speaker1, got {merge.speaker1}"
        assert merge.speaker2 is None, f"Expected None speaker2, got {merge.speaker2}"


def test_domain_merge_basic():
    """Test basic domain merge: 'example.' + 'com' -> 'example.com'"""
    sentences = ["Visit example.", "Com for more info"]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "example.com" in result[0], f"Expected 'example.com' in: {result[0]}"
    assert "for more info" in result[0], f"Expected remainder in: {result[0]}"

    assert len(metadata) >= 1, "Expected at least 1 merge"
    domain_merges = [m for m in metadata if m.merge_type == 'domain']
    assert len(domain_merges) == 1, f"Expected 1 domain merge, got {len(domain_merges)}"


def test_domain_merge_natural_language_guard():
    """
    Test natural language guard prevents false domain merges.

    Example: "jugar." + "Es que vamos..." should NOT merge as "jugar.es"
    because it's a long natural language sentence, not a domain mention.
    """
    sentences = [
        "Eso lo seguiremos haciendo, pero jugar tenis juntos, bueno, si es que yo aprendo y soy capaz de jugar.",
        "Es que vamos a tratar de tener lecciones de tenis en Colombia."
    ]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 2, f"Expected 2 sentences (no merge), got {len(result)}: {result}"
    assert "jugar.es" not in ' '.join(result), f"Should not contain 'jugar.es': {result}"

    domain_merges = [m for m in metadata if m.merge_type == 'domain' and not m.reason.startswith('skipped')]
    assert len(domain_merges) == 0, f"Expected 0 domain merges, got {len(domain_merges)}"


def test_domain_merge_short_sentence():
    """Test domain merge works for short sentences (< 50 chars)"""
    sentences = ["Visit google.", "Com"]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "google.com" in result[0], f"Expected 'google.com' in: {result[0]}"


def test_domain_merge_spanish_proper_noun_guard():
    """
    Regression for v0.8.5: Spanish .es should not merge proper nouns.

    The Spanish TLD `es` collides with the verb "es" (3rd-person singular
    of "ser"). When a Spanish sentence ends with a proper noun like
    "Nate." or "Pedro." and the next sentence starts with "Es ...", the
    capitalized-label heuristic must NOT justify a domain merge such as
    "Nate.es" or "Pedro.es".
    """
    cases = [
        (
            "Que es otro sitio interesante de Bolivia como lo decía Nate.",
            "Es considerada la carretera más peligrosa del mundo pero a la "
            "gente que le encanta la adrenalina y la aventura.",
            "Nate.es",
        ),
        (
            "Hablamos con nuestro amigo Pedro.",
            "Es un experto en cocina italiana de toda la vida.",
            "Pedro.es",
        ),
    ]

    for first, second, forbidden in cases:
        sentences = [first, second]
        formatter = SentenceFormatter('es', speaker_segments=None)
        result, metadata = formatter.format(sentences)
        result = _texts(result)

        assert len(result) == 2, (
            f"Expected 2 sentences (no merge) for {first!r} + {second!r}, "
            f"got {len(result)}: {result}"
        )
        joined = ' '.join(result)
        assert forbidden not in joined, (
            f"Should not contain '{forbidden}': {result}"
        )

        domain_merges = [
            m for m in metadata
            if m.merge_type == 'domain' and not m.reason.startswith('skipped')
        ]
        assert len(domain_merges) == 0, (
            f"Expected 0 domain merges, got {len(domain_merges)}"
        )


def test_domain_merge_spanish_lowercase_brand_still_merges():
    """
    Real Spanish brand mentions with lowercase labels must still merge.

    The proper-noun guard added in v0.8.5 only blocks capitalized labels.
    A genuine spoken brand reference like "Consulta marca." + "es para
    noticias" should still merge into "marca.es".
    """
    sentences = ["Consulta marca.", "es para noticias."]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "marca.es" in result[0], f"Expected 'marca.es' in: {result[0]}"


def test_domain_merge_spanish_lowercase_label_capitalized_es_guard():
    """
    Regression for v0.10.6: Spanish .es must not merge when the next
    sentence starts with the capitalized verb "Es", even if the previous
    sentence's trailing label is lowercase/short.

    The v0.8.5 guard only blocked capitalized *labels* (e.g. "Nate."), so
    a lowercase-label case like "...deja una reseña." + "Es la mejor
    manera..." slipped through and merged into "reseña.es", lowercasing the
    verb "Es". A capitalized "es" token is a sentence start, not a TLD.
    Reproduced in audio-files/Episodio294.txt for Episodio294.mp3.
    """
    first = "Si tú no lo has hecho, por favor deja una reseña."
    second = "Es la mejor manera en que puedes mostrar agradecimiento."

    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format([first, second])
    result = _texts(result)

    assert len(result) == 2, (
        f"Expected 2 sentences (no merge), got {len(result)}: {result}"
    )
    joined = ' '.join(result)
    assert "reseña.es" not in joined, f"Should not contain 'reseña.es': {result}"
    assert any(s.startswith("Es la mejor") for s in result), (
        f"Second sentence should still start with capitalized 'Es': {result}"
    )

    domain_merges = [
        m for m in metadata
        if m.merge_type == 'domain' and not m.reason.startswith('skipped')
    ]
    assert len(domain_merges) == 0, (
        f"Expected 0 domain merges, got {len(domain_merges)}"
    )


def test_domain_merge_capitalized_label():
    """Test domain merge works for capitalized labels (brand names)"""
    sentences = ["Check out Google.", "Com for search"]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "Google.com" in result[0], f"Expected 'Google.com' in: {result[0]}"


def test_domain_merge_triple():
    """Test triple domain merge: 'example.' + 'com' + 'Y mas' -> 'example.com Y mas'"""
    sentences = ["Visit example.", "com", "Y más información aquí"]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "example.com" in result[0], f"Expected 'example.com' in: {result[0]}"
    assert "más información" in result[0], f"Expected remainder in: {result[0]}"


@pytest.mark.parametrize("first, reply", [
    ("El libro que más me gustó en el colegio fue el Quijote, de Cervantes.", "Exacto."),
    ("Uno de los discos más vendidos de ese año es Antología, de Shakira.", "Claro."),
])
def test_one_word_reply_after_de_name_stays_separate(first, reply, tmp_path):
    """A one-word reply is not joined to a sentence ending in ", de <Name>."."""
    segments = [
        {'start': 0.0, 'end': 5.0, 'text': first},
        {'start': 5.5, 'end': 6.5, 'text': reply},
    ]
    speakers = [
        {'start': 0.0, 'end': 5.2, 'speaker': 'SPEAKER_00'},
        {'start': 5.4, 'end': 6.6, 'speaker': 'SPEAKER_01'},
    ]
    paragraphs = transcript(f"{first} {reply}", 'es', tmp_path,
                            segments=segments, speaker_segments=speakers, paragraphs=True)
    assert paragraphs == [first, reply]


def test_decimal_merge_basic():
    """Test basic decimal merge: '99.' + '9%' -> '99.9%'"""
    sentences = ["The accuracy is 99.", "9% de los casos"]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "99.9%" in result[0], f"Expected '99.9%' in: {result[0]}"
    assert "de los casos" in result[0], f"Expected remainder in: {result[0]}"

    decimal_merges = [m for m in metadata if m.merge_type == 'decimal']
    assert len(decimal_merges) == 1, f"Expected 1 decimal merge, got {len(decimal_merges)}"


def test_decimal_merge_without_percent():
    """Test decimal merge without percent: '121.' + '73' -> '121.73'"""
    sentences = ["The distance is 121.", "73 meters"]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert "121.73" in result[0], f"Expected '121.73' in: {result[0]}"
    assert "meters" in result[0], f"Expected remainder in: {result[0]}"


def test_emphatic_merge_spanish():
    """Test Spanish emphatic word merge: 'No.' + 'No.' + 'No.' -> 'No, no, no.'"""
    sentences = ["No.", "No.", "No."]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "No, no, no.", f"Expected 'No, no, no.', got: {result[0]}"

    emphatic_merges = [m for m in metadata if m.merge_type == 'emphatic']
    assert len(emphatic_merges) == 1, f"Expected 1 emphatic merge, got {len(emphatic_merges)}"


def test_emphatic_merge_spanish_si():
    """Test Spanish 'si' normalization: 'Si.' + 'si.' + 'Si.' -> 'Si, si, si.'"""
    sentences = ["Si.", "si.", "Sí."]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "Sí, sí, sí.", f"Expected 'Sí, sí, sí.', got: {result[0]}"


def test_emphatic_merge_french():
    """Test French emphatic word merge: 'Non.' + 'Non.' -> 'Non, non.'"""
    sentences = ["Non.", "Non."]
    formatter = SentenceFormatter('fr', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "Non, non.", f"Expected 'Non, non.', got: {result[0]}"


def test_emphatic_merge_german():
    """Test German emphatic word merge: 'Nein.' + 'Nein.' -> 'Nein, nein.'"""
    sentences = ["Nein.", "Nein."]
    formatter = SentenceFormatter('de', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "Nein, nein.", f"Expected 'Nein, nein.', got: {result[0]}"


def test_emphatic_merge_portuguese():
    """Portuguese emphatic merge, including the ASR-dropped-accent repair.

    The 'pt' branch of _merge_emphatic_words() shipped in v0.12.0 with no test.
    Whisper frequently drops Portuguese diacritics, so 'nao' must normalize to
    'não' the way 'si' normalizes to 'sí' in Spanish.
    """
    sentences = ["Não.", "nao.", "Não."]
    formatter = SentenceFormatter('pt', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "Não, não, não.", f"Expected 'Não, não, não.', got: {result[0]}"
    assert sum(1 for m in metadata if m.merge_type == 'emphatic') == 1


def test_emphatic_merge_portuguese_sim():
    """'Sim.' repeats merge too."""
    formatter = SentenceFormatter('pt', speaker_segments=None)
    result, _ = formatter.format(["Sim.", "Sim."])
    result = _texts(result)

    assert len(result) == 1, f"Expected 1 sentence, got {len(result)}: {result}"
    assert result[0] == "Sim, sim.", f"Expected 'Sim, sim.', got: {result[0]}"


def test_no_emphatic_merge_for_unsupported_language():
    """Test that emphatic merge doesn't happen for unsupported languages"""
    sentences = ["No.", "No.", "No."]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)

    assert len(result) == 3, f"Expected 3 sentences (no merge), got {len(result)}: {result}"


def test_multiple_merge_types():
    """Test that multiple merge types can be applied in sequence"""
    sentences = [
        "Visit google.",
        "Com for 99.",
        "9% accuracy",
        "No.",
        "No.",
        "No."
    ]
    formatter = SentenceFormatter('es', speaker_segments=None)
    result, metadata = formatter.format(sentences)
    result = _texts(result)

    assert any("google.com" in s for s in result), f"Expected domain merge in: {result}"
    assert any("99.9%" in s for s in result), f"Expected decimal merge in: {result}"
    assert any("No, no, no" in s for s in result), f"Expected emphatic merge in: {result}"

    merge_types = {m.merge_type for m in metadata if not m.reason.startswith('skipped')}
    assert 'domain' in merge_types, f"Expected domain merge in metadata: {merge_types}"
    assert 'decimal' in merge_types, f"Expected decimal merge in metadata: {merge_types}"
    assert 'emphatic' in merge_types, f"Expected emphatic merge in metadata: {merge_types}"


def test_merge_provenance_tracking():
    """Test that merge provenance is correctly tracked"""
    sentences = ["Visit google.", "Com for search"]
    formatter = SentenceFormatter('en', speaker_segments=None)
    result, metadata = formatter.format(sentences)

    assert len(metadata) == 1, f"Expected 1 metadata entry, got {len(metadata)}"

    m = metadata[0]
    assert m.merge_type == 'domain', f"Expected merge_type 'domain', got {m.merge_type}"
    assert m.sentence1_idx == 0, f"Expected sentence1_idx 0, got {m.sentence1_idx}"
    assert m.sentence2_idx == 1, f"Expected sentence2_idx 1, got {m.sentence2_idx}"
    assert m.reason == 'domain_pattern_match', f"Expected reason 'domain_pattern_match', got {m.reason}"
    assert m.before_text1 == "Visit google.", f"Expected before_text1 'Visit google.', got {m.before_text1}"
    assert m.before_text2 == "Com for search", f"Expected before_text2 'Com for search', got {m.before_text2}"
    assert "google.com" in m.after_text, f"Expected 'google.com' in after_text: {m.after_text}"
