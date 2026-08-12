from __future__ import annotations

import math
import struct
import wave

import pytest

from sermon_editor.analysis.waveform import (
    WaveformError,
    WaveformFeatures,
    build_and_save_waveform_cache,
    build_waveform_features,
    low_energy_intervals,
    refine_boundaries,
)
from sermon_editor.utils.intervals import intersects


def _write_synthetic_wav(path) -> None:
    sample_rate = 1_000
    parts: list[int] = []
    # silence, a short energetic event, silence, speech-like tone, silence
    for index in range(300):
        if 100 <= index < 130:
            value = int(0.35 * 32767 * math.sin(index * 0.9))
        elif 150 <= index < 250:
            value = int(0.20 * 32767 * math.sin(index * 0.25))
        else:
            value = 0
        parts.append(value)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack("<" + "h" * len(parts), *parts))


def test_waveform_cache_is_repeatable_and_persistable(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    cache = tmp_path / "waveform.json"
    _write_synthetic_wav(audio)
    first = build_and_save_waveform_cache(audio, cache, hop_seconds=0.010)
    second = build_waveform_features(audio, hop_seconds=0.010)
    assert first.rms == second.rms
    assert first.source_sha256 == second.source_sha256
    assert len(first.rms) == 30
    assert first.duration_seconds == pytest.approx(0.3)

    quiet = low_energy_intervals(first, threshold=0.01, minimum_seconds=0.02)
    assert quiet
    assert any(start == pytest.approx(0.0) for start, _ in quiet)


def test_waveform_cache_rejects_nonfinite_features(tmp_path) -> None:
    with pytest.raises(WaveformError, match="non-finite"):
        WaveformFeatures(
            source_audio=str(tmp_path / "analysis.wav"),
            source_sha256="fixture",
            sample_rate=1_000,
            channels=1,
            sample_width_bytes=2,
            frame_count=1,
            hop_seconds=0.010,
            rms=(float("nan"),),
            peak=(0.0,),
            duration_seconds=0.001,
        )


def test_waveform_cache_rejects_inconsistent_frame_dimensions(tmp_path) -> None:
    with pytest.raises(WaveformError, match="feature count"):
        WaveformFeatures(
            source_audio=str(tmp_path / "analysis.wav"),
            source_sha256="fixture",
            sample_rate=1_000,
            channels=1,
            sample_width_bytes=2,
            frame_count=20,
            hop_seconds=0.010,
            rms=(0.0,),
            peak=(0.0,),
            duration_seconds=0.020,
        )


def test_boundary_refinement_passes_and_does_not_cross_protected_speech(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _write_synthetic_wav(audio)
    features = build_waveform_features(audio, hop_seconds=0.010)
    result = refine_boundaries(
        features,
        0.100,
        0.130,
        protected_intervals=[(0.150, 0.250)],
        search_radius_seconds=0.050,
        pre_padding_seconds=0.020,
        post_padding_seconds=0.020,
    )
    assert result.succeeded
    assert result.interval is not None
    assert not intersects(result.interval, [(0.150, 0.250)])
    assert result.protected_overlap_seconds == 0.0
    assert result.left_score is not None
    assert result.right_score is not None
    assert result.quiet_margin_seconds > 0.0


def test_boundary_refinement_demotes_when_no_quiet_transition_exists(tmp_path) -> None:
    audio = tmp_path / "continuous-speech.wav"
    sample_rate = 1_000
    values = [int(0.18 * 32767 * math.sin(index * 0.37)) for index in range(300)]
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(struct.pack("<" + "h" * len(values), *values))
    features = build_waveform_features(audio, hop_seconds=0.010)

    result = refine_boundaries(features, 0.100, 0.130, search_radius_seconds=0.050)

    assert result.status == "REFINEMENT_FAILED"
    assert result.succeeded is False


def test_boundary_refinement_demotes_raw_speech_overlap(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _write_synthetic_wav(audio)
    features = build_waveform_features(audio, hop_seconds=0.010)
    result = refine_boundaries(features, 0.120, 0.170, protected_intervals=[(0.150, 0.250)])
    assert result.status == "RAW_SPEECH_OVERLAP"
    assert result.succeeded is False
    assert result.protected_overlap_seconds == pytest.approx(0.020)
