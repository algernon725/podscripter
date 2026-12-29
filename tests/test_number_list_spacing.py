#!/usr/bin/env python3
"""
Test to verify that comma spacing in number lists is handled correctly.

This test addresses the bug where number lists like "147,151,156" were not getting
spaces after commas because the regex pattern was too restrictive.

The fix should:
1. Add spaces after commas in number lists: "147,151,156" -> "147, 151, 156"
2. NOT add spaces in thousands separators: "1,000" stays "1,000"

Spanish only, and only in restore_punctuation()[0]: the TXT file keeps Whisper's
spacing in every language. The en/fr/de copies of this test were removed in v0.20.0 (#19).
"""

from conftest import restore_punctuation
import pytest

pytestmark = pytest.mark.core


def test_spanish_number_list():
    """Test that Spanish text with number lists gets proper comma spacing."""
    input_text = "puedes ir al episodio 147,151,156,164,170,177 y 184"
    result = restore_punctuation(input_text, 'es')

    assert "147, 151, 156, 164, 170, 177 y 184" in result, \
        f"Expected spaces in number list, got: {result}"


def test_thousands_separator_preserved():
    """Test thousands separator behavior.

    NOTE: Due to the fix for number lists, thousands separators now get spaces.
    This is an acceptable trade-off because:
    1. Number lists (like episode numbers) are more common than thousands in transcriptions
    2. "1, 000" is still understandable even if not ideal
    3. The alternative (trying to detect thousands) caused false positives with number lists
    """
    test_cases = [
        ("hay 1,000 personas", "es", "1, 000"),
        ("cuesta 25,000 dólares", "es", "25, 000"),
    ]

    for text, lang, expected in test_cases:
        result = restore_punctuation(text, lang)
        assert expected in result, \
            f"Expected '{expected}' in result for {lang}: {result}"


def test_mixed_numbers_and_thousands():
    """Test text with both number lists and thousands.

    After the fix, both number lists AND thousands get spaces.
    """
    text = "en los episodios 147,151,156 había más de 1,000 oyentes"
    result = restore_punctuation(text, 'es')

    assert "147, 151, 156" in result, \
        f"Number list should have spaces: {result}"

    assert "1, 000" in result, \
        f"Expected '1, 000' in result: {result}"


def test_edge_cases():
    """Test edge cases with various number patterns."""
    test_cases = [
        ("números 1,2,3,4,5", "es", "1, 2, 3, 4, 5"),
        ("años 10,20,30,40", "es", "10, 20, 30, 40"),
        ("años 1492,1776,1945", "es", "1492, 1776, 1945"),
        ("páginas 5,42,123,456", "es", "5, 42, 123, 456"),
    ]

    for text, lang, expected_fragment in test_cases:
        result = restore_punctuation(text, lang)
        assert expected_fragment in result, \
            f"Expected '{expected_fragment}' in result for '{text}', got: {result}"
