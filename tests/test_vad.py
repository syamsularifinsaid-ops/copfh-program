from __future__ import annotations

import wave

import pytest

from sermon_editor.analysis import vad as vad_module
from sermon_editor.analysis.vad import AnalysisDependencyError, VADResult, _read_pcm_wav_tensor


def test_pcm_wav_tensor_reads_stereo_without_python_integer_expansion(tmp_path) -> None:
    pytest.importorskip("torch")
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(8_000)
        handle.writeframes(b"\x00\x00\x00\x00\xff\x7f\x01\x80")

    tensor, sample_rate = _read_pcm_wav_tensor(path, target_sample_rate=8_000)

    assert sample_rate == 8_000
    assert tensor.tolist() == pytest.approx([0.0, 0.0])


def test_vad_cache_rejects_invalid_speech_intervals() -> None:
    with pytest.raises(AnalysisDependencyError, match="invalid speech interval"):
        VADResult.from_dict(
            {
                "backend": "silero",
                "model_version": "fixture",
                "intervals": [[0.5, float("nan")]],
            }
        )


def test_silero_uses_a_packaged_local_model_resource() -> None:
    pytest.importorskip("silero_vad")
    assert vad_module._local_silero_model_resource().endswith("silero_vad.jit")


def test_silero_missing_local_model_fails_without_download(monkeypatch) -> None:
    class MissingResource:
        def joinpath(self, _name):
            return self

        def is_file(self) -> bool:
            return False

        def __str__(self) -> str:
            return "missing-silero-vad.jit"

    monkeypatch.setattr(vad_module.importlib_resources, "files", lambda _package: MissingResource())
    with pytest.raises(AnalysisDependencyError, match="automatic model downloads are disabled"):
        vad_module._local_silero_model_resource()
