#!/usr/bin/env python3
"""
Keeps Dockerfile and Dockerfile.rocm in step.

Dockerfile.rocm is a second copy of most of Dockerfile, so a version changed in only one of
them would make the AMD image behave differently without anyone noticing.
"""

import re
import shlex
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

REPO_ROOT = Path(__file__).resolve().parent.parent

# The AMD image needs its own builds of these, so their versions may differ.
AMD_SPECIFIC = {"torch", "torchaudio", "torchcodec", "ctranslate2"}


def _commands(filename):
    """The Dockerfile's shell commands as word lists, without comments and line breaks."""
    lines = (REPO_ROOT / filename).read_text(encoding="utf-8").splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("#")).replace("\\\n", " ")
    return [
        shlex.split(command)
        for line in text.splitlines() if line.startswith("RUN ")
        for command in line.removeprefix("RUN ").split("&&")
    ]


def _installed(filename, *installer):
    """{package: requirement as written} for every `<installer> ... <package>` command."""
    packages = {}
    for words in _commands(filename):
        if tuple(words[:len(installer)]) == installer:
            for word in words[len(installer):]:
                match = re.fullmatch(r"([A-Za-z][\w.-]*)([<>=!~].*)?", word)
                if match:
                    packages[match.group(1).lower()] = word
    return packages


def _base_image(filename):
    return re.search(r"^FROM (.+)$", (REPO_ROOT / filename).read_text(encoding="utf-8"), re.M).group(1)


def test_shared_packages_match():
    normal, rocm = (_installed(f, "pip", "install") for f in ("Dockerfile", "Dockerfile.rocm"))
    assert {"faster-whisper", "pyannote.audio", "av", "torch"} <= normal.keys(), "the Dockerfile was not read correctly"
    names = (normal.keys() | rocm.keys()) - AMD_SPECIFIC
    different = {n: (normal.get(n), rocm.get(n)) for n in sorted(names) if normal.get(n) != rocm.get(n)}
    assert not different, (
        f"Package: (Dockerfile, Dockerfile.rocm) = {different}. Change both files, or add the "
        "package to AMD_SPECIFIC if the AMD image really needs another version."
    )


def test_same_base_image_and_system_packages():
    assert _base_image("Dockerfile") == _base_image("Dockerfile.rocm")
    normal, rocm = (_installed(f, "apt-get", "install") for f in ("Dockerfile", "Dockerfile.rocm"))
    assert "ffmpeg" in normal, "the Dockerfile was not read correctly"
    assert normal == rocm
