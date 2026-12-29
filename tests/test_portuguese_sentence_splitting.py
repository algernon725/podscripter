#!/usr/bin/env python3
"""
Test Portuguese sentence splitting and formatting.

Mirrors the per-language splitting suites for en/fr/de. Cases marked xfail are
limitations shared with en/fr/de, not
Portuguese-specific regressions -- see the individual reasons.
"""

import pytest
from conftest import restore_punctuation, transcript

pytestmark = pytest.mark.core

PORTUGUESE_SPLITTING_CASES = [
    pytest.param(
        "olá como vai você hoje",
        "Olá, como vai você hoje?",
        id="greeting-with-question",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "é importante que todos estejam presentes",
        "É importante que todos estejam presentes.",
        id="subordinate-clause-stays-one-sentence",
    ),
    pytest.param(
        "eu acho que ele vem porque ele prometeu",
        "Eu acho que ele vem porque ele prometeu.",
        id="two-subordinate-clauses",
    ),
    pytest.param(
        "eu gostaria de um pouco mais de café",
        "Eu gostaria de um pouco mais de café.",
        id="comparative-particle-not-split",
    ),
    pytest.param(
        "você pode encontrar um bom apartamento aqui",
        "Você pode encontrar um bom apartamento aqui.",
        id="modal-plus-infinitive-not-split",
    ),
    pytest.param(
        "nós fomos dirigidos para a sala errada",
        "Nós fomos dirigidos para a sala errada.",
        id="auxiliary-plus-participle-not-split",
    ),
    pytest.param(
        "ele tem vinte e cinco anos de idade",
        "Ele tem vinte e cinco anos de idade.",
        id="number-plus-unit-not-split",
    ),
    pytest.param(
        "não sei o que dizer sobre isso",
        "Não sei o que dizer sobre isso.",
        id="declarative-gets-period",
    ),
    pytest.param(
        "eu sou o joão de lisboa portugal",
        "Eu sou o João de Lisboa, Portugal.",
        id="location-appositive-comma",
        marks=pytest.mark.xfail(
            reason="Accepted limitation (#13): lowercase input gets no proper-noun "
                   "capitalization, and punctuation missing from the input is not invented"
        ),
    ),
    pytest.param(
        "a que horas é a reunião amanhã",
        "A que horas é a reunião amanhã?",
        id="question-about-time",
        marks=pytest.mark.xfail(
            reason="Accepted limitation (#12, #13): no '?' in the input; implicit "
                   "questions are not detected from text alone"
        ),
    ),
]


@pytest.mark.parametrize("input_text,expected", PORTUGUESE_SPLITTING_CASES)
def test_portuguese_sentence_splitting(input_text, expected, tmp_path):
    """Test Portuguese sentence splitting and formatting."""
    assert transcript(input_text, 'pt', tmp_path) == expected


@pytest.mark.parametrize("text", [
    "eu moro no porto e trabalho com tecnologia",
    "ela foi para a praia com os amigos dela",
    "nós temos que falar sobre o projeto novo",
])
def test_portuguese_no_split_after_function_words(text):
    """Contractions and prepositions must never end a sentence."""
    result = restore_punctuation(text, 'pt')
    forbidden_endings = (
        ' no.', ' na.', ' do.', ' da.', ' dos.', ' das.', ' ao.', ' com.',
        ' para.', ' de.', ' em.', ' os.', ' as.', ' que.',
    )
    for bad in forbidden_endings:
        assert bad not in result, f"Split after function word in {result!r} ({bad!r})"
