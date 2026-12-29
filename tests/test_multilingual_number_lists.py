#!/usr/bin/env python3
"""
Test if the number list splitting bug affects English and French.
"""

import pytest

from conftest import transcript

pytestmark = pytest.mark.multilingual


def test_english_number_list(tmp_path):
    """Test if English number lists are also affected."""
    text = ("But if you want to listen to the previous episodes, "
            "you can go to episode 147, 151, 156, 164, 170, 177 and 184. "
            "The most recent episode in this series was episode 184.")

    paragraphs = transcript(text, 'en', tmp_path, paragraphs=True)

    standalone_184 = any(p.strip() in ["184.", "184"] for p in paragraphs)
    and_ending = any(p.strip().endswith("and.") for p in paragraphs)
    number_list_intact = any("177 and 184" in p for p in paragraphs)

    assert not standalone_184, "Bug: standalone '184.' paragraph found"
    assert not and_ending, "Bug: paragraph ending with 'and.' found"
    assert number_list_intact, "Number list '177 and 184' not preserved"


def test_french_number_list(tmp_path):
    """Test if French number lists are also affected."""
    text = ("Mais si tu veux écouter les épisodes précédents, "
            "tu peux aller à l'épisode 147, 151, 156, 164, 170, 177 et 184. "
            "L'épisode le plus récent de cette série était l'épisode 184.")

    paragraphs = transcript(text, 'fr', tmp_path, paragraphs=True)

    standalone_184 = any(p.strip() in ["184.", "184"] for p in paragraphs)
    et_ending = any(p.strip().endswith("et.") for p in paragraphs)
    number_list_intact = any("177 et 184" in p for p in paragraphs)

    assert not standalone_184, "Bug: standalone '184.' paragraph found"
    assert not et_ending, "Bug: paragraph ending with 'et.' found"
    assert number_list_intact, "Number list '177 et 184' not preserved"


def test_german_number_list(tmp_path):
    """Test if German number lists are also affected."""
    text = ("Aber wenn du die vorherigen Episoden hören möchtest, "
            "kannst du zu Episode 147, 151, 156, 164, 170, 177 und 184 gehen. "
            "Die neueste Episode in dieser Serie war Episode 184.")

    paragraphs = transcript(text, 'de', tmp_path, paragraphs=True)

    standalone_184 = any(p.strip() in ["184.", "184"] for p in paragraphs)
    und_ending = any(p.strip().endswith("und.") for p in paragraphs)
    number_list_intact = any("177 und 184" in p for p in paragraphs)

    assert not standalone_184, "Bug: standalone '184.' paragraph found"
    assert not und_ending, "Bug: paragraph ending with 'und.' found"
    assert number_list_intact, "Number list '177 und 184' not preserved"


def test_portuguese_number_list(tmp_path):
    """Test if Portuguese number lists are also affected."""
    text = ("Mas se você quiser ouvir os episódios anteriores, "
            "pode ir ao episódio 147, 151, 156, 164, 170, 177 e 184. "
            "O episódio mais recente desta série foi o episódio 184.")

    paragraphs = transcript(text, 'pt', tmp_path, paragraphs=True)

    standalone_184 = any(p.strip() in ["184.", "184"] for p in paragraphs)
    e_ending = any(p.strip().endswith(" e.") for p in paragraphs)
    number_list_intact = any("177 e 184" in p for p in paragraphs)

    assert not standalone_184, "Bug: standalone '184.' paragraph found"
    assert not e_ending, "Bug: paragraph ending with 'e.' found"
    assert number_list_intact, "Number list '177 e 184' not preserved"
