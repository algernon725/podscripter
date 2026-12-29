"""
Regression tests for Spanish intro formatting and exclamation handling, from
Episodio174. Text only: no audio or models, so they run in the default suite.
"""

import re

import pytest

from conftest import transcript

pytestmark = pytest.mark.core


def normalize(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip())
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    return t


def test_no_exclamation_plus_period(tmp_path):
    out = transcript("Hola a todos bienvenidos a Españolistos", "es", tmp_path)
    norm = normalize(out)
    assert "!." not in norm, f"Found forbidden sequence '!.': {norm}"


def test_greeting_and_question_formatting(tmp_path):
    """Whisper's greeting comma and mid-sentence '¿' reach the transcript (#39)."""
    text = "Hola para todos, ¿cómo están?"
    assert transcript(text, "es", tmp_path) == text
