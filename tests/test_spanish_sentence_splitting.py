"""
Test to reproduce and fix Spanish sentence splitting issues
"""

import pytest

from conftest import transcript

pytestmark = pytest.mark.core


@pytest.mark.parametrize("input_text,expected", [
    pytest.param(
        "es importante que todos estén presentes",
        "Es importante que todos estén presentes.",
        id="importance_statement",
    ),
    pytest.param(
        "ayer fuimos al museo y después comimos en un restaurante muy bonito",
        "Ayer fuimos al museo y después comimos en un restaurante muy bonito.",
        id="past_tense_narrative",
    ),
])
def test_spanish_sentence_splitting(input_text, expected, tmp_path):
    """Test Spanish sentence splitting issues."""
    result = transcript(input_text, 'es', tmp_path)
    assert result.strip() == expected.strip(), (
        f"got {result!r}, expected {expected!r}"
    )
