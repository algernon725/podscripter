#!/usr/bin/env python3
"""
Test to reproduce and fix French sentence splitting issues
"""

import pytest
from conftest import transcript

pytestmark = pytest.mark.core

FRENCH_SPLITTING_CASES = [
    pytest.param(
        "il est important que tout le monde soit présent",
        "Il est important que tout le monde soit présent.",
        id="statement-about-importance",
    ),
    pytest.param(
        "je voudrais me présenter",
        "Je voudrais me présenter.",
        id="formal-introduction",
    ),
    pytest.param(
        "merci pour votre temps aujourd'hui",
        "Merci pour votre temps aujourd'hui.",
        id="polite-closing",
    ),
]


@pytest.mark.parametrize("input_text,expected", FRENCH_SPLITTING_CASES)
def test_french_sentence_splitting(input_text, expected, tmp_path):
    """Test French sentence splitting issues."""
    assert transcript(input_text, 'fr', tmp_path) == expected
