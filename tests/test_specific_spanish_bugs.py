"""
Focused test for the four specific Spanish transcription bugs mentioned by the user.
"""

import pytest

from conftest import transcript

pytestmark = pytest.mark.core


@pytest.mark.parametrize("text", [
    "Exactamente, yo sé muy poco de todo",
    "Todo en general en esta área nunca he tenido muy buen conocimiento",
    "También sí",
    "Es el que le dice al empleado que ya no va a trabajar más",
])
def test_bug1_missing_end_punctuation(text, tmp_path):
    """Bug 1: Sentences must end with proper punctuation."""
    result = transcript(text, 'es', tmp_path)
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"


@pytest.mark.parametrize("text", [
    "Todo en general en esta área nunca he tenido muy buen conocimiento,",
    "También sí,",
    "Es el que le dice al empleado que ya no va a trabajar más,",
])
def test_bug2_trailing_commas(text, tmp_path):
    """Bug 2: Sentences must not end with a trailing comma."""
    result = transcript(text, 'es', tmp_path)
    assert not result.rstrip().endswith(','), f"Trailing comma: {result!r}"


@pytest.mark.parametrize("text", [
    "Despidan a los empleados por los siguientes dos o tres meses, ¿no",
])
def test_bug3_inverted_question_marks_mid_sentence(text, tmp_path):
    """Bug 3: Inverted question marks should not appear fused to preceding punctuation."""
    result = transcript(text, 'es', tmp_path)
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"
    assert '.¿' not in result, f"Period immediately followed by ¿: {result!r}"
    assert '?¿' not in result, f"? immediately followed by ¿: {result!r}"


def test_bug4_question_mark_after_period(tmp_path):
    """Bug 4: '.?¿' sequences should be cleaned up."""
    text = (
        "Vamos a levantar de esto, vamos a salir de esto, tenemos que "
        "reconocer.?¿La realidad, estar conscientes de qué está pasando "
        "alrededor de nosotros, ser conscientes de que sí"
    )
    result = transcript(text, 'es', tmp_path)
    assert '.?¿' not in result, f"Found .?¿ sequence: {result!r}"
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"
