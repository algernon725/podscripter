#!/usr/bin/env python3
"""
Test to reproduce and fix German sentence splitting issues
"""

import pytest
from conftest import transcript

pytestmark = pytest.mark.core

GERMAN_SPLITTING_CASES = [
    pytest.param(
        # Cased like Whisper's output: nothing capitalizes nouns or names (#19).
        "ich bin Hans aus Berlin, Deutschland",
        "Ich bin Hans aus Berlin, Deutschland.",
        id="introduction-one-sentence",
    ),
    pytest.param(
        "ich heiße Anna und ich wohne in München",
        "Ich heiße Anna und ich wohne in München.",
        id="introduction-with-conjunction",
    ),
    pytest.param(
        "es ist wichtig, dass alle anwesend sind",
        "Es ist wichtig, dass alle anwesend sind.",
        id="statement-about-importance",
    ),
    pytest.param(
        "ich möchte mich vorstellen",
        "Ich möchte mich vorstellen.",
        id="formal-introduction",
    ),
    pytest.param(
        "danke für deine Zeit heute",
        "Danke für deine Zeit heute.",
        id="polite-closing",
    ),
    pytest.param(
        "Es kostet 3.5 Euro.",
        "Es kostet 3.5 Euro.",
        id="decimal-number-stays-in-one-sentence",
    ),
]


@pytest.mark.parametrize("input_text,expected", GERMAN_SPLITTING_CASES)
def test_german_sentence_splitting(input_text, expected, tmp_path):
    """Test German sentence splitting issues."""
    assert transcript(input_text, 'de', tmp_path) == expected
