"""
Test to verify that punctuation is preserved correctly in transcription output.
"""

import pytest

from conftest import transcript

pytestmark = pytest.mark.core


@pytest.mark.parametrize("text", [
    "Hola a todos",
    "Bienvenidos a Españolistos",
    "Españolistos es el podcast que te va a ayudar a estar listo para hablar español",
    "Españolistos te prepara para hablar español en cualquier lugar, a cualquier hora y en cualquier situación",
    "Recuerdas todos esos momentos en los que no supiste qué decir",
    "Esos momentos en los que no pudiste mantener una conversación",
    "Pues tranquilo",
    "Españolistos es la herramienta que estabas buscando para mejorar tu español",
])
def test_punctuation_preservation(text, tmp_path):
    """Test that punctuation is preserved correctly for individual sentences."""
    result = transcript(text, 'es', tmp_path)
    assert result and result.strip(), f"Empty result for input: {text}"
    assert result.strip()[-1] in '.!?¿¡', \
        f"Result doesn't end with punctuation: '{result}'"


def test_full_text_punctuation(tmp_path):
    """Test punctuation restoration on a full transcription-like text block."""
    full_text = (
        "Hola a todos "
        "Bienvenidos a Españolistos "
        "Españolistos es el podcast que te va a ayudar a estar listo para hablar español "
        "Españolistos te prepara para hablar español en cualquier lugar, a cualquier hora y en cualquier situación "
        "Recuerdas todos esos momentos en los que no supiste qué decir "
        "Esos momentos en los que no pudiste mantener una conversación "
        "Pues tranquilo "
        "Españolistos es la herramienta que estabas buscando para mejorar tu español"
    )

    result = transcript(full_text, 'es', tmp_path)
    assert result and result.strip(), f"Empty result for full text input"
    assert result.strip()[-1] in '.!?', \
        f"Full text result doesn't end with punctuation: '{result}'"
