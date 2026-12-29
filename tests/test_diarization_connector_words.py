#!/usr/bin/env python3
"""
Connector words ("y", "and", "et", "und") at a Whisper edge, with diarization.

When the same speaker goes on after the edge, the sentence must not be split before
the connector. When another speaker takes over, it must.
"""

import pytest

from conftest import transcript

pytestmark = pytest.mark.core


# Long enough for a Whisper edge to count (over 25 words, 30 in es): without
# speaker information, every one of these splits at the edge.
CASES = [
    # From Episodio212
    ('es', 'Andrea siempre tiene muchos sueños que está recordando en la mañana',
     'Y yo no recuerdo muchos sueños pero ella me cuenta cinco o seis sueños diferentes que tuvo esa misma noche'),
    ('en', 'I love reading books about the history of every country we visit',
     'And I enjoy learning new things every day with my friends from the old school'),
    ('en', 'She really wanted to go to the big concert with all her friends',
     "But she couldn't make it on time because the last train left the station early"),
    ('fr', "J'aime beaucoup lire des livres sur l'histoire de tous les pays visités",
     "Et j'aime apprendre de nouvelles choses tous les jours avec mes amis de la vieille école"),
    ('fr', 'Elle voulait vraiment partir au grand concert avec toutes ses amies hier',
     'Mais elle ne pouvait pas arriver à temps parce que le dernier train était déjà parti'),
    ('de', 'Ich lese sehr gerne Bücher über die Geschichte aller Länder dieser Welt',
     'Und ich lerne jeden Tag gerne neue Dinge mit meinen Freunden aus der alten Schule'),
    ('de', 'Sie wollte wirklich gerne mit allen Freundinnen auf das große Konzert in Berlin',
     'Aber sie konnte nicht rechtzeitig ankommen weil der letzte Zug schon früh abgefahren war'),
]
IDS = ['es-y', 'en-and', 'en-but', 'fr-et', 'fr-mais', 'de-und', 'de-aber']


def _run(language, first, second, tmp_path, speakers=None):
    segments = [
        {'start': 0.0, 'end': 5.0, 'text': first},
        {'start': 5.0, 'end': 10.0, 'text': second},
    ]
    if speakers:
        speakers = [
            {'start': 0.0, 'end': 5.0, 'speaker': speakers[0]},
            {'start': 5.0, 'end': 10.0, 'speaker': speakers[1]},
        ]
    return transcript(f'{first} {second}', language, tmp_path,
                      segments=segments, speaker_segments=speakers, paragraphs=True)


@pytest.mark.parametrize('language,first,second', CASES, ids=IDS)
def test_same_speaker_continues_after_connector(language, first, second, tmp_path):
    assert len(_run(language, first, second, tmp_path)) == 2, 'Case no longer splits without speakers'
    assert _run(language, first, second, tmp_path, ('SPEAKER_00', 'SPEAKER_00')) == [
        f'{first} {second[0].lower()}{second[1:]}.'
    ]


@pytest.mark.parametrize('language,first,second', CASES, ids=IDS)
def test_new_speaker_splits_before_connector(language, first, second, tmp_path):
    assert _run(language, first, second, tmp_path, ('SPEAKER_00', 'SPEAKER_01')) == [f'{first}.', f'{second}.']
