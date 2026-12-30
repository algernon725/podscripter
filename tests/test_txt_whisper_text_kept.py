"""The TXT output keeps what Whisper wrote at sentence starts and ends (#19, #22, #25, #27, #28)."""

import pytest

from conftest import transcript
from punctuation_restorer import restore_punctuation

pytestmark = pytest.mark.core


def _same_speaker(first, second, tmp_path):
    """Transcript of two Whisper segments inside one diarized turn."""
    segments = [
        {'start': 0.0, 'end': 2.0, 'text': first},
        {'start': 2.0, 'end': 4.0, 'text': second},
    ]
    speakers = [{'start': 0.0, 'end': 4.0, 'speaker': 'SPEAKER_00'}]
    return transcript(f'{first} {second}', 'es', tmp_path,
                      segments=segments, speaker_segments=speakers)


def test_connector_that_opens_a_question_is_not_merged(tmp_path):
    """Episodio313: was "¿Correcto y pañales?" (#25)."""
    assert _same_speaker('Correcto.', '¿Y pañales?', tmp_path) == 'Correcto. ¿Y pañales?'


def test_plain_connector_still_merges(tmp_path):
    out = _same_speaker('Me gusta mucho el trabajo.', 'Y este proyecto también.', tmp_path)
    assert out == 'Me gusta mucho el trabajo y este proyecto también.'


@pytest.mark.parametrize('language,text', [
    ('en', 'But like cousins or…'),
    ('fr', 'Mais comme des cousins ou…'),
    ('de', 'Aber wie Cousins oder…'),
    ('pt', 'Mas como primos ou…'),
])
def test_final_ellipsis_gets_no_period(language, text, tmp_path):
    """Was "or…." in en/fr/de/pt; Spanish was fixed in v0.19.1 (#28)."""
    assert transcript(text, language, tmp_path) == text


@pytest.mark.parametrize('language,text,expected', [
    ('es', '29 dólares al mes.', '29 dólares al mes.'),        # Episodio312: was "29 Dólares"
    ('es', '¿29 dólares al mes?', '¿29 dólares al mes?'),
    ('en', '1st place goes to you.', '1st place goes to you.'),  # was "1St place"
    ('fr', '29 euros par mois.', '29 euros par mois.'),
    ('it', '29 euro al mese.', '29 euro al mese.'),
    ('es', '5. utiliza tarjetas.', '5. Utiliza tarjetas.'),    # list item: still capitalized
])
def test_word_after_leading_number(language, text, expected, tmp_path):
    assert transcript(text, language, tmp_path) == expected


def test_decimals_kept(tmp_path):
    text = ('Qué significa eso de que hay una alfabetización del 99.9% de la población. '
            'También hablaremos de 121.73 kilómetros.')
    assert transcript(text, 'es', tmp_path) == text


@pytest.mark.parametrize('language,text', [
    ('en', 'Hello everyone, I came from New York City.'),   # was "Hello, everyone", "New, York"
    ('fr', 'Bonjour à tous. Où est-il ?'),                  # was "Bonjour, à tous", "est-t-il"
    ('de', 'Weißt du, ich glaube, das ist der erste Tag.'),  # was ", Ich glaube", "der Erste Tag"
    ('pt', 'Olá a todos, eu moro em São Paulo.'),           # was "Olá, a todos", "São, Paulo"
    # Real Whisper text (Episodio313, 321, 318)
    ('es', 'Muy bien, Nate. Ya seguimos leyendo.'),         # was "Nate ya seguimos"
    ('es', 'Tiene un promedio de 2,27 por encuentro.'),     # was "2, 27"
    ('es', 'Wow, suena... quiero ir yo también.'),          # was "... Quiero"
])
def test_no_formatting_only_in_the_returned_string(language, text, tmp_path):
    """The removed rules rewrote correct text, but only in restore_punctuation()[0] (#19, #22)."""
    returned, sentences = restore_punctuation(text, language)
    assert returned == ' '.join(s.text for s in sentences) == text
    assert transcript(text, language, tmp_path) == text
