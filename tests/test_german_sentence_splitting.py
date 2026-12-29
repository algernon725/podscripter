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
        "erinnerst du dich an all diese momente als du nicht wusstest was du sagen solltest",
        "Erinnerst du dich an all diese Momente, als du nicht wusstest, was du sagen solltest?",
        id="question-with-question-mark",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "hallo wie geht es dir heute",
        "Hallo, wie geht es dir heute?",
        id="greeting-with-question",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "ich heiße Anna und ich wohne in München",
        "Ich heiße Anna und ich wohne in München.",
        id="introduction-with-conjunction",
    ),
    pytest.param(
        "um wie viel uhr ist das treffen morgen",
        "Um wie viel Uhr ist das Treffen morgen?",
        id="question-about-time",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "es ist wichtig, dass alle anwesend sind",
        "Es ist wichtig, dass alle anwesend sind.",
        id="statement-about-importance",
    ),
    pytest.param(
        "kannst du mir bei diesem projekt helfen",
        "Kannst du mir bei diesem Projekt helfen?",
        id="request-for-help",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "ich möchte mich vorstellen",
        "Ich möchte mich vorstellen.",
        id="formal-introduction",
    ),
    pytest.param(
        "wo hast du deutsch gelernt",
        "Wo hast du Deutsch gelernt?",
        id="question-about-learning",
        marks=pytest.mark.xfail(reason="Accepted limitation (#12, #13): no '?' in the input; implicit questions are not detected from text alone"),
    ),
    pytest.param(
        "danke für deine Zeit heute",
        "Danke für deine Zeit heute.",
        id="polite-closing",
    ),
    pytest.param(
        "er kauft z b brot und milch",
        "Er kauft z. B. Brot und Milch.",
        id="abbreviation-zB-should-not-split",
        marks=pytest.mark.xfail(reason="Accepted limitation (#13): punctuation missing from the input is not invented"),
    ),
    pytest.param(
        "es kostet 3 5 euro",
        "Es kostet 3.5 Euro.",
        id="decimal-number-keeps-dot",
        marks=pytest.mark.xfail(reason="Accepted limitation (#13): punctuation missing from the input is not invented"),
    ),
    pytest.param(
        "er sagte ich komme gleich",
        "Er sagte: Ich komme gleich.",
        id="reported-speech-with-colon",
        marks=pytest.mark.xfail(reason="Accepted limitation (#13): punctuation missing from the input is not invented"),
    ),
    pytest.param(
        "wie schön das ist",
        "Wie schön das ist!",
        id="exclamation-form",
        marks=pytest.mark.xfail(reason="Accepted limitation (#13): punctuation missing from the input is not invented"),
    ),
    pytest.param(
        "ich glaube dass er kommt weil er zugesagt hat",
        "Ich glaube, dass er kommt, weil er zugesagt hat.",
        id="multiple-subordinate-clauses-with-commas",
        marks=pytest.mark.xfail(reason="Accepted limitation (#13): punctuation missing from the input is not invented"),
    ),
]


@pytest.mark.parametrize("input_text,expected", GERMAN_SPLITTING_CASES)
def test_german_sentence_splitting(input_text, expected, tmp_path):
    """Test German sentence splitting issues."""
    assert transcript(input_text, 'de', tmp_path) == expected
