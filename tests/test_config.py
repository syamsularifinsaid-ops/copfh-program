from __future__ import annotations

import pytest

from sermon_editor.config import ConfigError, config_as_dict, config_from_dict, default_config, load_config


def test_default_config_preserves_source_and_uses_safe_review_rates() -> None:
    config = default_config()
    assert config.preserve_source is True
    assert config.hardware.gpu_heavy_jobs_concurrency == 1
    assert config.review.playback_rates == (1.0, 1.5, 2.0, 3.0, 4.0)
    assert config.media.video_codec == "h264_nvenc"
    assert config.sed.candidate_threshold == pytest.approx(0.20)
    assert config.sed.high_confidence_threshold == pytest.approx(0.85)
    assert config.bible.enabled is True
    assert config.bible.majesty_path and config.bible.majesty_path.endswith("마제스티.bbl.mybible")
    assert config.bible.kjv_path and config.bible.kjv_path.endswith("KJV.SQLite3")


def test_config_is_serializable() -> None:
    data = config_as_dict()
    assert data["language"] == "ko"
    assert data["hardware"]["prefer_gpu"] is True
    assert data["review"]["default_mode"] == "REVIEW_ONLY"
    assert data["alignment"] == {
        "enabled": True,
        "backend": "whisperx",
        "required": False,
        "fallback_to_asr_timestamps": True,
        "language": "ko",
        "device": "cuda",
        "model_dir": None,
        "python_path": None,
    }


def test_config_exposes_default_alignment_policy() -> None:
    raw = config_as_dict()
    raw["alignment"] = {
        "enabled": True,
        "backend": "whisperx",
        "required": False,
        "fallback_to_asr_timestamps": True,
        "language": "ko",
        "device": "cuda",
        "model_dir": "C:/models/whisperx",
        "python_path": "C:/venvs/whisperx/Scripts/python.exe",
    }
    config = config_from_dict(raw)
    assert config.alignment.enabled is True
    assert config.alignment.backend == "whisperx"
    assert config.alignment.required is False
    assert config.alignment.fallback_to_asr_timestamps is True
    assert config.alignment.language == "ko"
    assert config.alignment.model_dir == "C:/models/whisperx"
    assert config.alignment.python_path == "C:/venvs/whisperx/Scripts/python.exe"


def test_config_exposes_project_bible_corpora_policy() -> None:
    raw = config_as_dict()
    raw["bible"] = {
        "enabled": True,
        "majesty_path": "C:/bible/마제스티.bbl.mybible",
        "kjv_path": "C:/bible/KJV.SQLite3",
        "include_version_label": True,
        "deduplicate_references": True,
        "strict_parallel_keys": True,
    }
    config = config_from_dict(raw)
    assert config.bible.enabled is True
    assert config.bible.majesty_path == "C:/bible/마제스티.bbl.mybible"
    assert config.bible.kjv_path == "C:/bible/KJV.SQLite3"


def test_config_exposes_waveform_and_silence_thresholds() -> None:
    raw = config_as_dict()
    raw["waveform"]["boundary_quiet_energy_threshold"] = 0.031
    raw["silence"]["low_energy_threshold"] = 0.011
    config = config_from_dict(raw)
    assert config.waveform.boundary_quiet_energy_threshold == pytest.approx(0.031)
    assert config.silence.low_energy_threshold == pytest.approx(0.011)


def test_config_rejects_string_where_a_phrase_list_is_required(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("fillers:\n  custom_phrases: 음\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="custom_phrases"):
        load_config(path)


def test_stored_config_rejects_malformed_lists() -> None:
    raw = config_as_dict()
    raw["sed"]["target_labels"] = "Cough"
    with pytest.raises(ConfigError, match="target_labels"):
        config_from_dict(raw)


def test_config_rejects_settings_that_weaken_source_or_speech_safety() -> None:
    raw = config_as_dict()
    raw["preserve_source"] = False
    with pytest.raises(ConfigError, match="preserve_source"):
        config_from_dict(raw)

    raw = config_as_dict()
    raw["decision"]["auto_cut_max_speech_overlap_seconds"] = 0.01
    with pytest.raises(ConfigError, match="auto_cut_max_speech_overlap_seconds"):
        config_from_dict(raw)


def test_config_does_not_treat_false_string_as_truthy() -> None:
    raw = config_as_dict()
    raw["preserve_source"] = "false"
    with pytest.raises(ConfigError, match="preserve_source"):
        config_from_dict(raw)

    raw = config_as_dict()
    raw["asr"]["local_files_only"] = "false"
    with pytest.raises(ConfigError, match="local_files_only"):
        config_from_dict(raw)


def test_config_rejects_non_local_asr_download_mode() -> None:
    raw = config_as_dict()
    raw["asr"]["local_files_only"] = False
    with pytest.raises(ConfigError, match="local_files_only"):
        config_from_dict(raw)


def test_config_requires_asr_word_timestamps_for_speech_protection() -> None:
    raw = config_as_dict()
    raw["asr"]["word_timestamps"] = False
    with pytest.raises(ConfigError, match="word_timestamps"):
        config_from_dict(raw)


def test_config_rejects_implicit_cpu_asr_and_unknown_backend() -> None:
    raw = config_as_dict()
    raw["asr"]["device"] = "cpu"
    with pytest.raises(ConfigError, match="asr.device=cuda"):
        config_from_dict(raw)

    raw = config_as_dict()
    raw["asr"]["backend"] = "unknown"
    with pytest.raises(ConfigError, match="Unsupported ASR backend"):
        config_from_dict(raw)


def test_config_exposes_and_validates_optional_nvenc_codecs() -> None:
    raw = config_as_dict()
    raw["media"]["video_codec"] = " HEVC_NVENC "
    config = config_from_dict(raw)
    assert config.media.video_codec == "hevc_nvenc"

    raw["media"]["video_codec"] = "libx264"
    with pytest.raises(ConfigError, match="media.video_codec"):
        config_from_dict(raw)
