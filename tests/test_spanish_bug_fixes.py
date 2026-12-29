"""
Test file for Spanish transcription bug fixes.
Tests the four specific bugs mentioned by the user.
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
    """Sentences must end with proper punctuation, not nothing."""
    result = transcript(text, 'es', tmp_path)
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"


@pytest.mark.parametrize("text", [
    "Todo en general en esta área nunca he tenido muy buen conocimiento,",
    "También sí,",
    "Es el que le dice al empleado que ya no va a trabajar más,",
])
def test_bug2_trailing_commas(text, tmp_path):
    """Sentences must not end with a trailing comma."""
    result = transcript(text, 'es', tmp_path)
    assert not result.rstrip().endswith(','), f"Trailing comma: {result!r}"


@pytest.mark.parametrize("text", [
    "No se ha desestabilizado la economía, pero sabemos que en la mayoría sí.¿Así que por eso queremos analizar un poquito por qué está sucediendo esto y muchos de ustedes ya sabrán esas razones, si les gusta leer,",
    "Despidan a los empleados por los siguientes dos o tres meses, ¿no",
    "Sé cómo explicar un bailout en español, ¿tú sabes?¿No sé qué es eso",
])
def test_bug3_inverted_question_marks_mid_sentence(text, tmp_path):
    """Inverted question marks should not appear improperly fused to preceding punctuation."""
    result = transcript(text, 'es', tmp_path)
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"
    assert '.¿' not in result, f"Period immediately followed by ¿: {result!r}"
    assert '?¿' not in result, f"? immediately followed by ¿: {result!r}"


def test_bug4_question_mark_after_period(tmp_path):
    """'.?¿' sequences should be cleaned up."""
    text = "Vamos a levantar de esto, vamos a salir de esto, tenemos que reconocer.?¿La realidad, estar conscientes de qué está pasando alrededor de nosotros, ser conscientes de que sí"
    result = transcript(text, 'es', tmp_path)
    assert '.?¿' not in result, f"Found .?¿ sequence: {result!r}"
    assert result[-1] in '.?!', f"Missing end punctuation: {result!r}"


# NOTE: test_additional_question_detection (unpunctuated wh-word questions) was
# retired in v0.18.0 with the sentence-similarity model (#34); verb-first cases
# went in v0.8.2. Text-only question detection is an accepted limitation (#12).


def test_complex_spanish_text(tmp_path):
    """Test with more complex Spanish text that might have multiple issues."""
    complex_text = (
        "Exactamente yo sé muy poco de todo Todo en general en esta área "
        "nunca he tenido muy buen conocimiento También sí Es el que le dice "
        "al empleado que ya no va a trabajar más No se ha desestabilizado la "
        "economía pero sabemos que en la mayoría sí ¿Así que por eso queremos "
        "analizar un poquito por qué está sucediendo esto y muchos de ustedes "
        "ya sabrán esas razones si les gusta leer Despidan a los empleados por "
        "los siguientes dos o tres meses ¿no Sé cómo explicar un bailout en "
        "español ¿tú sabes ¿No sé qué es eso Vamos a levantar de esto vamos "
        "a salir de esto tenemos que reconocer ¿La realidad estar conscientes "
        "de qué está pasando alrededor de nosotros ser conscientes de que sí"
    )
    result = transcript(complex_text, 'es', tmp_path)
    assert len(result) > 0, "Result should not be empty"
    assert result[-1] in '.?!', f"Result should end with punctuation: {result!r}"
