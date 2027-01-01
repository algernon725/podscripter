#!/usr/bin/env python3
"""
Whisper on the GPU (`--device cuda`): the CPU fallbacks and the banner's GPU line.

Uses fake models, so no GPU is needed. A GPU problem must cost the user time, not the transcript,
and the banner must not claim a GPU that isn't used.
"""

import types

import pytest

import podscripter

pytestmark = pytest.mark.core

GPU = "AMD Radeon AI PRO R9700, 32 GB"


class FakeModel:
    def __init__(self, error=None):
        self.error = error

    def transcribe(self, audio, **kwargs):
        def segments():  # lazy, like faster-whisper: errors appear while reading the segments
            yield types.SimpleNamespace(start=0.0, end=1.0, text=" Hola a todos.")
            if self.error:
                raise self.error
        return segments(), types.SimpleNamespace(language="es", language_probability=1.0)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Transcribe a fake file; returns (result, the (device, compute type) of every model load)."""
    media = tmp_path / "clip.mp3"
    media.write_bytes(b"")

    def _run(*, gpu=True, gpu_error=None, load_error=None, **kwargs):
        loads = []

        def load(model_name, device, compute_type, cpu_threads):
            loads.append((device, compute_type))
            if device == "cuda" and load_error:
                raise load_error
            return FakeModel(gpu_error if device == "cuda" else None)

        monkeypatch.setattr(podscripter, "_load_model", load)
        monkeypatch.setattr(podscripter, "_whisper_gpu_available", lambda: gpu)
        monkeypatch.setattr(podscripter, "_detect_gpu", lambda: GPU if gpu else None)
        result = podscripter.transcribe(str(media), language="es", single_call=True, write_output=False, **kwargs)
        return result, loads

    return _run


@pytest.mark.parametrize("problem, loads", [
    ({"gpu_error": RuntimeError("out of memory")}, [("cuda", "float16"), ("cpu", "auto")]),
    ({"load_error": RuntimeError("no kernel image")}, [("cuda", "float16"), ("cpu", "auto")]),
    ({"gpu": False, "compute_type": "float16"}, [("cpu", "auto")]),
])
def test_gpu_problem_still_gives_the_whole_transcript(run, caplog, problem, loads):
    with caplog.at_level("WARNING", logger="podscripter"):
        result, actual_loads = run(device="cuda", **problem)
    assert actual_loads == loads, "must end on the CPU, with a compute type the CPU supports"
    assert [s["text"] for s in result["segments"]] == [" Hola a todos."], "no lost or repeated text"
    assert "CPU" in caplog.text, "the user must be told that the CPU was used"


@pytest.mark.parametrize("kwargs, expected", [
    ({}, "disabled"),
    ({"device": "cuda"}, f"enabled for transcription ({GPU})"),
    ({"device": "cuda", "gpu": False}, "disabled (no usable GPU found)"),
])
def test_banner_says_whether_the_gpu_is_used(run, caplog, kwargs, expected):
    with caplog.at_level("INFO", logger="podscripter"):
        run(**kwargs)
    assert [m for m in caplog.messages if m.startswith("GPU:")] == [f"GPU:              {expected}"]


@pytest.mark.parametrize("whisper, diarization, expected", [
    ("cuda", "cuda", f"enabled for transcription and speaker diarization ({GPU})"),
    ("cpu", "cuda", f"enabled for speaker diarization ({GPU})"),
])
def test_banner_names_the_steps_on_the_gpu(monkeypatch, whisper, diarization, expected):
    monkeypatch.setattr(podscripter, "_detect_gpu", lambda: GPU)
    assert podscripter._gpu_status(whisper, diarization, True) == expected
