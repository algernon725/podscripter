#!/usr/bin/env python3
"""
Device selection for speaker diarization (`--diarization-device`).

Uses a fake pyannote pipeline, so no GPU or model is needed. Guards the two ways a
GPU run can cost a user their speaker labels, and Whisper staying on its own device.
"""

import sys
import types

import numpy as np
import pytest
import torch

import podscripter
import speaker_diarization

pytestmark = pytest.mark.core


class FakePipeline:
    """Records where each part was moved; optionally fails when run on the GPU."""

    def __init__(self, gpu_error=None):
        self.device = "cpu"
        self.gpu_error = gpu_error
        self._segmentation = types.SimpleNamespace(device="cpu", to=self._move_segmentation)

    def _move_segmentation(self, device):
        self._segmentation.device = device.type

    def to(self, device):
        self.device = self._segmentation.device = device.type

    def __call__(self, audio, **params):
        if self.device == "cuda" and self.gpu_error:
            raise self.gpu_error
        turn = types.SimpleNamespace(start=0.0, end=2.0)
        return types.SimpleNamespace(speaker_diarization=[(turn, "SPEAKER_00")])


@pytest.mark.parametrize("hip_version, segmentation_device", [("6.4", "cpu"), (None, "cuda")])
def test_only_amd_keeps_segmentation_on_cpu(monkeypatch, hip_version, segmentation_device):
    monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
    pipeline = FakePipeline()
    speaker_diarization._move_pipeline_to_gpu(pipeline)
    assert pipeline.device == "cuda", "the embedding model must move to the GPU"
    assert pipeline._segmentation.device == segmentation_device, (
        f"wrong segmentation device for torch.version.hip={hip_version!r}"
    )


def test_gpu_failure_falls_back_to_cpu(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        speaker_diarization, "_load_pipeline",
        lambda token: FakePipeline(gpu_error=RuntimeError("miopenStatusUnknownError")),
    )
    monkeypatch.setattr("faster_whisper.audio.decode_audio", lambda *a, **k: np.zeros(16000, dtype=np.float32))
    media = tmp_path / "clip.mp3"
    media.write_bytes(b"")

    with caplog.at_level("WARNING", logger="podscripter"):
        result = speaker_diarization.diarize_audio(str(media), device="cuda")

    assert result["num_speakers"] == 1, "speaker labels must survive a GPU failure"
    assert result["device"] == "cpu", "the result must say it came from the CPU"
    assert "miopenStatusUnknownError" in caplog.text, "the GPU error must be reported"


@pytest.mark.parametrize("kwargs, expected", [
    ({"diarization_device": "cuda"}, ("cuda", "cpu")),
    ({"device": "cuda"}, ("cuda", "cuda")),
    ({}, ("cpu", "cpu")),
])
def test_diarization_device_does_not_change_whisper_device(monkeypatch, tmp_path, kwargs, expected):
    seen = {}

    def fake_diarize(media_file, **kw):
        seen["diarization"] = kw["device"]
        return {"speaker_boundaries": [], "segments": []}

    def stop_model_load(model_name, device, *args):
        seen.setdefault("whisper", device)  # a failed GPU load is tried again on the CPU
        raise RuntimeError("stop")

    fake_module = types.ModuleType("speaker_diarization")
    fake_module.diarize_audio = fake_diarize
    monkeypatch.setitem(sys.modules, "speaker_diarization", fake_module)
    monkeypatch.setattr(podscripter, "_load_model", stop_model_load)
    monkeypatch.setattr(podscripter, "_whisper_gpu_available", lambda: True)
    media = tmp_path / "clip.mp3"
    media.write_bytes(b"")

    with pytest.raises(podscripter.ModelLoadError):
        podscripter.transcribe(str(media), write_output=False, enable_diarization=True, quiet=True, **kwargs)
    assert (seen["diarization"], seen["whisper"]) == expected
