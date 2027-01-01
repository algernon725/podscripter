#!/usr/bin/env python3
"""
Test to reproduce and fix English sentence splitting issues
"""

import pytest
from conftest import transcript

pytestmark = pytest.mark.core

ENGLISH_SPLITTING_CASES = [
    pytest.param(
        "And President Trump is putting the D. C. Police Department under federal control.",
        "And President Trump is putting the D.C. Police Department under federal control.",
        id="do-not-split-dotted-acronym-DC",
    ),
    pytest.param(
        "He calls the U. S. Capitol a place of unchecked crime and squalor.",
        "He calls the U.S. Capitol a place of unchecked crime and squalor.",
        id="do-not-split-dotted-acronym-US",
    ),
    pytest.param(
        "it is important that everyone is present",
        "It is important that everyone is present.",
        id="statement-about-importance",
    ),
    pytest.param(
        "i would like to introduce myself",
        "I would like to introduce myself.",
        id="formal-introduction",
    ),
    pytest.param(
        "thank you for your time today",
        "Thank you for your time today.",
        id="polite-closing",
    ),
]


@pytest.mark.parametrize("input_text,expected", ENGLISH_SPLITTING_CASES)
def test_english_sentence_splitting(input_text, expected, tmp_path):
    """Test English sentence splitting issues."""
    assert transcript(input_text, 'en', tmp_path) == expected
