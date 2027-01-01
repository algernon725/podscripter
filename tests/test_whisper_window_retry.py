#!/usr/bin/env python3
"""
When Whisper repeats a phrase over and over, or stops writing punctuation, that window is redone.

Both spread through the previous text that each window gets. In Episodio319, `large-v3` wrote a
run of "¡Gracias!" in place of real sentences. In Episodio311, it wrote a list of words without
punctuation, and then the last ten minutes of the episode too.
"""
import inspect
from types import SimpleNamespace

import pytest
from faster_whisper import WhisperModel
from faster_whisper.transcribe import TranscriptionOptions

import podscripter

LONG_TEXT = list(range(200))  # previous text, as tokens
BARE = ["<start>", "<es>", "<transcribe>"]
SPEECH = "Te invito a que te decidas a seguir con tu proceso del español."
LOOP = "¡Gracias! ¡Gracias! ¡Gracias! ¡Gracias! ¡Gracias!"


@pytest.mark.parametrize("text, expected", [
    (LOOP, True),
    ("se puede decir, se puede decir, se puede decir, se puede decir", True),
    ("Thank you for watching. Thank you for watching. Thank you for watching. Thank you for watching.", True),
    ("ご視聴ありがとうございました。ご視聴ありがとうございました。ご視聴ありがとうございました。ご視聴ありがとうございました。", True),
    (SPEECH, False),
    # Real speech in Episodio313 and 321.
    ("No, no, no, no, no. Escucha bien. Escucha, edicto. Yo no dije adicto.", False),
    ("Ah, ¿en serio? Sí, sí, sí, sí.", False),
    # Three in a row: a whole sentence counts, a word that speakers go back to doesn't (Episodio317).
    ("I can't wait to see my favorite singer. I can't wait to see my favorite singer. I can't wait to see my favorite singer.", True),
    ("Alojamientos. ¿Alojamientos? Alojamientos.", False),
    ("Yo llegué a mi casa a las once anoche. Yo llegué a mi casa a las once anoche.", False),
    ("", False),
])
def test_is_looping(text, expected):
    assert podscripter._is_looping(text) is expected


@pytest.mark.parametrize("before, text, expected", [
    ("Me encanta este grupo. Tengo muchas ganas de verlo. Tengo muchas ganas de verlo.", "Tengo muchas ganas de verlo. Estoy feliz.", True),
    ("Me encanta este grupo. Tengo muchas ganas de verlo. Tengo muchas ganas de verlo.", "Estoy feliz.", False),
    ("Tengo muchas ganas de verlo. " * 3, "Estoy feliz.", False),  # over before this window
])
def test_is_looping_across_two_windows(before, text, expected):
    assert podscripter._is_looping(text, before) is expected


def run_window(monkeypatch, answers, previous_text=LONG_TEXT, previous_words="Hola, ¿cómo estás?"):
    """
    Run one window. `answers` maps an attempt to (text, log probability); an attempt is the
    previous text it gets and the number of temperatures faster-whisper may try.
    """
    attempts = []

    def generate(self, encoder_output, prompt, tokenizer, options):
        attempts.append((prompt[1:-len(BARE)], len(options.temperatures)))
        names = {len(LONG_TEXT): "all", podscripter.RETRY_PROMPT_TOKENS: "end", 0: "none"}
        text, avg_logprob = answers[names.get(len(attempts[-1][0]), "few"), attempts[-1][1]]
        return SimpleNamespace(sequences_ids=[text], no_speech_prob=0.0), avg_logprob, 0.0, 1.0

    def get_prompt(self, tokenizer, previous_tokens, without_timestamps=False, prefix=None, hotwords=None):
        return ["<previous>", *previous_tokens, *BARE] if previous_tokens else BARE

    monkeypatch.setattr(WhisperModel, "generate_with_fallback", generate)
    monkeypatch.setattr(WhisperModel, "get_prompt", get_prompt)
    values = dict.fromkeys(inspect.signature(TranscriptionOptions).parameters)
    values.update(temperatures=[0.0, 0.2], compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6)
    model = podscripter._WindowRetryModel.__new__(podscripter._WindowRetryModel)  # no model files needed
    prompt = get_prompt(model, None, previous_text)
    result = model.generate_with_fallback(None, prompt, SimpleNamespace(decode=lambda text: text if isinstance(text, str) else previous_words), TranscriptionOptions(**values))
    return result[0].sequences_ids[0], attempts


def test_redo_keeps_the_style_when_the_words_agree(monkeypatch):
    unpunctuated = "te invito a que te decidas a seguir con tu proceso del español"
    text, attempts = run_window(monkeypatch, {("all", 1): (LOOP, -0.1), ("none", 2): (unpunctuated, -0.1), ("end", 1): (SPEECH, -0.1)})
    assert text == SPEECH
    assert attempts == [(LONG_TEXT, 1), ([], 2), (LONG_TEXT[-podscripter.RETRY_PROMPT_TOKENS:], 1)]


def test_redo_with_the_end_of_the_previous_text_may_go_on_longer(monkeypatch):
    """The redo without previous text often stops a sentence earlier; the next window then goes on from there."""
    longer = SPEECH + " Yo sé que todos vivimos ocupados."
    text, _ = run_window(monkeypatch, {("all", 1): (LOOP, -0.1), ("none", 2): (SPEECH, -0.1), ("end", 1): (longer, -0.1)})
    assert text == longer


@pytest.mark.parametrize("with_end_of_previous_text", [
    LOOP,
    SPEECH + " " + LOOP,
    "Te invito a que te decidas.",  # speech skipped
    "Gracias.",
])
def test_redo_without_previous_text_wins_when_speech_is_missing(monkeypatch, with_end_of_previous_text):
    answers = {("all", 1): (LOOP, -0.1), ("none", 2): (SPEECH, -0.1), ("end", 1): (with_end_of_previous_text, -0.1)}
    text, _ = run_window(monkeypatch, answers)
    assert text == SPEECH


@pytest.mark.parametrize("previous_text", [[], [1, 2, 3]])
def test_little_or_no_previous_text_goes_straight_to_none(monkeypatch, previous_text):
    text, attempts = run_window(monkeypatch, {("few", 1): (LOOP, -0.1), ("none", 1): (LOOP, -0.1), ("none", 2): (SPEECH, -0.1)}, previous_text)
    assert text == SPEECH
    assert attempts == [(previous_text, 1), ([], 2)]


def test_normal_window_runs_once_with_all_previous_text(monkeypatch):
    text, attempts = run_window(monkeypatch, {("all", 1): (SPEECH, -0.1)})
    assert text == SPEECH
    assert attempts == [(LONG_TEXT, 1)], "a window that doesn't loop must keep its context and not run twice"


def test_unsure_window_still_gets_faster_whispers_own_retries(monkeypatch):
    _, attempts = run_window(monkeypatch, {("all", 1): (SPEECH, -2.0), ("all", 2): (SPEECH, -0.5)})
    assert attempts == [(LONG_TEXT, 1), (LONG_TEXT, 2)]


def test_third_repeat_at_the_start_of_a_window_is_redone(monkeypatch):
    """Two copies end one window, the third starts the next and takes the place of speech."""
    line = "Tengo muchas ganas de verlo en la tele."
    answers = {("all", 1): (line + " Estoy feliz.", -0.1), ("none", 2): (SPEECH, -0.1), ("end", 1): (line + " " + SPEECH, -0.1)}
    text, _ = run_window(monkeypatch, answers, previous_words=f"{line} {line}")
    assert text == SPEECH


PUNCTUATED = (
    "Lo que pasa es que nosotros estamos en una cordillera, la de los Andes. Son una serie de montañas. "
    "En el punto más alto, las temperaturas pueden llegar a bajo cero."
)
UNPUNCTUATED = PUNCTUATED.replace(",", "").replace(".", "")


def test_window_without_punctuation_is_redone(monkeypatch):
    text, attempts = run_window(monkeypatch, {("all", 1): (UNPUNCTUATED, -0.1), ("none", 1): (PUNCTUATED, -0.1)})
    assert text == PUNCTUATED
    assert attempts == [(LONG_TEXT, 1), ([], 1)]


@pytest.mark.parametrize("redone", [
    UNPUNCTUATED,  # no better
    "Bueno, hoy vamos a hablar de otra cosa. ¿Listos? Entonces, empecemos.",  # other words
    LOOP,
])
def test_window_without_punctuation_is_kept_when_the_redo_is_not_better(monkeypatch, redone):
    text, _ = run_window(monkeypatch, {("all", 1): (UNPUNCTUATED, -0.1), ("none", 1): (redone, -0.1)})
    assert text == UNPUNCTUATED


def test_language_without_punctuation_is_not_redone(monkeypatch):
    _, attempts = run_window(monkeypatch, {("all", 1): (UNPUNCTUATED, -0.1)}, previous_words="hola cómo estás")
    assert attempts == [(LONG_TEXT, 1)], "Thai, for example, has no punctuation to bring back"


def test_faster_whisper_still_has_the_hooks():
    """The retry overrides a method that faster-whisper doesn't document."""
    assert list(inspect.signature(WhisperModel.generate_with_fallback).parameters) == ["self", "encoder_output", "prompt", "tokenizer", "options"]
    assert "self.generate_with_fallback(" in inspect.getsource(WhisperModel.generate_segments)
    tokenizer = SimpleNamespace(sot_prev="<previous>", sot_sequence=BARE, no_timestamps="<no times>")
    model = SimpleNamespace(max_length=448)
    assert WhisperModel.get_prompt(model, tokenizer, []) == BARE
    assert WhisperModel.get_prompt(model, tokenizer, [1, 2]) == ["<previous>", 1, 2, *BARE]


def test_load_model_uses_the_retry(monkeypatch):
    monkeypatch.setattr(WhisperModel, "__init__", lambda self, *args, **kwargs: None)
    assert isinstance(podscripter._load_model("large-v3", "cpu", "auto", 1), podscripter._WindowRetryModel)
