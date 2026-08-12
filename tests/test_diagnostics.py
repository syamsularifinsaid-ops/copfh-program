from __future__ import annotations

import sermon_editor.cli as cli_module
from sermon_editor.diagnostics import (
    DoctorReport,
    GpuDevice,
    doctor_exit_code,
    parse_nvenc_encoders,
    nvenc_encoder_available,
    parse_nvidia_smi_csv,
    run_doctor,
)


def test_parse_nvenc_encoders_only_returns_known_encoders() -> None:
    output = """
 V..... h264_nvenc           NVIDIA NVENC H.264 encoder
 V..... hevc_nvenc           NVIDIA NVENC hevc encoder
 V..... libx264              libx264 H.264 encoder
 V..... av1_nvenc            NVIDIA NVENC AV1 encoder
"""
    assert parse_nvenc_encoders(output) == ["h264_nvenc", "hevc_nvenc", "av1_nvenc"]


def test_nvenc_encoder_selection_checks_the_requested_codec() -> None:
    status = {"available": True, "encoders": ["h264_nvenc", "hevc_nvenc"]}
    assert nvenc_encoder_available(status, "HEVC_NVENC") is True
    assert nvenc_encoder_available(status, "av1_nvenc") is False


def test_parse_nvidia_smi_csv() -> None:
    devices = parse_nvidia_smi_csv("NVIDIA GeForce RTX 5060 Ti, 12.0, 595.79, 16311\n")
    assert devices == [
        GpuDevice(
            name="NVIDIA GeForce RTX 5060 Ti",
            compute_capability="12.0",
            driver_version="595.79",
            memory_total_mib="16311",
        )
    ]


def test_doctor_exit_code_requires_gate_unless_cpu_is_explicit() -> None:
    report = DoctorReport(
        generated_at_utc="now",
        python={},
        platform={},
        ffmpeg={},
        ffprobe={},
        nvidia_smi={},
        gpu={},
        pytorch={},
        ctranslate2={},
        nvenc={},
        execution_mode="CPU_FALLBACK_EXPLICIT",
        overall_status="BLOCKED",
    )
    assert doctor_exit_code(report) == 2
    assert doctor_exit_code(report, allow_cpu=True) == 0


def test_doctor_default_target_gate_is_visible_in_report(monkeypatch) -> None:
    monkeypatch.setattr(
        "sermon_editor.diagnostics.inspect_ffmpeg",
        lambda name: {
            "available": True,
            "path": name,
            "version": "fixture",
            "error": None,
        },
    )
    monkeypatch.setattr(
        "sermon_editor.diagnostics.inspect_nvidia_smi",
        lambda: {
            "available": True,
            "devices": [
                {
                    "name": "Other GPU",
                    "compute_capability": "8.6",
                    "driver_version": "fixture",
                    "memory_total_mib": "1000",
                }
            ],
            "device_count": 1,
            "error": None,
        },
    )
    monkeypatch.setattr(
        "sermon_editor.diagnostics.inspect_torch",
        lambda run_smoke=True: (
            {
                "installed": True,
                "cuda_available": True,
                "device_count": 1,
                "devices": [
                    {"name": "Other GPU", "compute_capability": "8.6", "index": 0}
                ],
                "error": None,
            },
            {"requested": run_smoke, "status": "PASS", "error": None},
        ),
    )
    monkeypatch.setattr(
        "sermon_editor.diagnostics.inspect_ctranslate2",
        lambda: {"installed": True, "cuda_device_count": 1, "version": "fixture", "error": None},
    )
    monkeypatch.setattr(
        "sermon_editor.diagnostics.inspect_nvenc",
        lambda _status: {"available": True, "encoders": ["h264_nvenc"], "error": None},
    )

    report = run_doctor()

    assert report.overall_status == "BLOCKED"
    assert report.gpu["target_name_match"] is False
    assert report.gpu["target_compute_capability_match"] is False
    assert any("Expected GPU name" in warning for warning in report.warnings)


def test_model_status_requires_panns_runtime_package_for_sed_ready(monkeypatch) -> None:
    original_find_spec = cli_module.importlib.util.find_spec

    def find_spec(name: str):
        if name == "panns_inference":
            return None
        return original_find_spec(name)

    monkeypatch.setattr(cli_module.importlib.util, "find_spec", find_spec)

    status = cli_module._model_status()

    assert status["sed"]["installed"] is False
    assert status["sed"]["ready"] is False


def test_model_status_reports_whisperx_cache_without_claiming_runtime_ready(
    monkeypatch, tmp_path
) -> None:
    cache_root = tmp_path / "huggingface" / "hub"
    snapshot = (
        cache_root
        / "models--kresnik--wav2vec2-large-xlsr-korean"
        / "snapshots"
        / "local"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"weights" * 150_000)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_root))

    original_find_spec = cli_module.importlib.util.find_spec

    def find_spec(name: str):
        if name == "whisperx":
            return None
        return original_find_spec(name)

    monkeypatch.setattr(cli_module.importlib.util, "find_spec", find_spec)

    status = cli_module._model_status()

    assert status["alignment"]["model_cache_present"] is True
    assert status["alignment"]["sentence_data_present"] is True
    assert status["alignment"]["ready"] is False
    assert status["alignment"]["model_cache_root"].endswith(
        "models--kresnik--wav2vec2-large-xlsr-korean"
    )


def test_model_status_accepts_a_ready_isolated_whisperx_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "inspect_whisperx_runtime",
        lambda _path: {
            "configured_path": "C:/venvs/whisperx/Scripts/python.exe",
            "exists": True,
            "installed": True,
            "version": "3.8.6",
            "sentence_data_present": True,
            "error": None,
        },
    )
    original_find_spec = cli_module.importlib.util.find_spec

    def find_spec(name: str):
        if name == "whisperx":
            return None
        return original_find_spec(name)

    monkeypatch.setattr(cli_module.importlib.util, "find_spec", find_spec)
    status = cli_module._model_status("C:/venvs/whisperx/Scripts/python.exe")

    assert status["alignment"]["local_installed"] is False
    assert status["alignment"]["installed"] is True
    assert status["alignment"]["version"] == "3.8.6"
    assert status["alignment"]["ready"] is True
