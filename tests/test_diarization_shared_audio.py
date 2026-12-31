#!/usr/bin/env python3
"""
Guards `_share_repeated_audio()`: diarization must run the speaker embedding model once
per audio window, and get the same embeddings as pyannote's own once-per-speaker code.

Uses pyannote's real model class with random weights, so nothing is downloaded. Fails if
a pyannote upgrade changes the methods the shortcut relies on.
"""

import pytest
import torch
from pyannote.audio.models.embedding import WeSpeakerResNet34

from speaker_diarization import _share_repeated_audio

pytestmark = pytest.mark.core


def test_repeated_windows_run_once_with_the_same_embeddings():
    torch.manual_seed(0)
    model = WeSpeakerResNet34().eval()
    windows = torch.randn(3, 1, 16000)
    # As pyannote batches them: a window's repeats are adjacent, and batch edges split groups.
    waveforms = windows[[0, 0, 1, 1, 1, 2]]
    masks = (torch.rand(6, 50) > 0.5).float()

    with torch.inference_mode():
        expected = model(waveforms, weights=masks)
        rows_run = []
        model.resnet.conv1.register_forward_hook(lambda m, inputs, out: rows_run.append(len(inputs[0])))
        _share_repeated_audio(model)
        actual = model(waveforms, weights=masks)

    assert rows_run == [3], f"expected one pass over the 3 distinct windows, got {rows_run}"
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
