from __future__ import annotations

from sermon_editor.media.probe import classify_vfr, parse_rate, probe_payload
from sermon_editor.media.vfr import build_vfr_plan


def test_parse_rate_supports_fractional_fps() -> None:
    assert parse_rate("30000/1001") == 30000 / 1001
    assert parse_rate("0/0") is None
    assert parse_rate("1e999") is None


def test_vfr_is_detected_from_observed_timestamps() -> None:
    result = classify_vfr(
        avg_frame_rate="25/1",
        r_frame_rate="25/1",
        frames=[
            {"best_effort_timestamp_time": "0.00"},
            {"best_effort_timestamp_time": "0.04"},
            {"best_effort_timestamp_time": "0.12"},
        ],
    )
    assert result.classification == "VFR"
    assert "timestamp" in result.reason


def test_disjoint_ffprobe_sample_windows_do_not_turn_long_cfr_into_vfr() -> None:
    result = classify_vfr(
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        frames=[
            {"best_effort_timestamp_time": "0.000"},
            {"best_effort_timestamp_time": "0.033333"},
            {"best_effort_timestamp_time": "0.066666"},
            {"best_effort_timestamp_time": "12.000"},
            {"best_effort_timestamp_time": "12.033333"},
            {"best_effort_timestamp_time": "12.066666"},
        ],
    )
    assert result.classification == "CFR"
    assert result.observed_frame_intervals == (0.033333,)


def test_cfr_boundary_double_interval_is_ignored_between_marked_windows() -> None:
    result = classify_vfr(
        avg_frame_rate="30000/1001",
        r_frame_rate="30000/1001",
        frames=[
            {"best_effort_timestamp_time": "0.000000", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "0.033367", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "0.066733", "_sermon_editor_sample_window": 0},
            # The next sample begins after one omitted boundary frame.
            {"best_effort_timestamp_time": "0.133467", "_sermon_editor_sample_window": 1},
            {"best_effort_timestamp_time": "0.166833", "_sermon_editor_sample_window": 1},
        ],
    )
    assert result.classification == "CFR"


def test_irregular_marked_window_tail_is_not_certified_cfr() -> None:
    result = classify_vfr(
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        frames=[
            {"best_effort_timestamp_time": "0.000000", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "0.033333", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "0.086000", "_sermon_editor_sample_window": 0},
        ],
    )
    assert result.classification in {"UNKNOWN", "VFR"}
    assert result.classification != "CFR"


def test_large_gap_inside_one_sample_window_is_not_certified_cfr() -> None:
    result = classify_vfr(
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        frames=[
            {"best_effort_timestamp_time": "0.000", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "0.033333", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "1.500000", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "1.533333", "_sermon_editor_sample_window": 0},
            {"best_effort_timestamp_time": "12.000", "_sermon_editor_sample_window": 1},
        ],
    )
    assert result.classification in {"UNKNOWN", "VFR"}
    assert result.classification != "CFR"


def test_vfr_inside_disjoint_sample_windows_remains_visible() -> None:
    result = classify_vfr(
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        frames=[
            {"best_effort_timestamp_time": "0.000"},
            {"best_effort_timestamp_time": "0.033333"},
            {"best_effort_timestamp_time": "0.066666"},
            {"best_effort_timestamp_time": "12.000"},
            {"best_effort_timestamp_time": "12.050000"},
            {"best_effort_timestamp_time": "12.100000"},
        ],
    )
    assert result.classification == "VFR"


def test_alternating_vfr_intervals_are_detected_even_with_equal_counts() -> None:
    timestamps = [0.0]
    for index in range(1, 9):
        timestamps.append(timestamps[-1] + (0.04 if index % 2 else 0.06))

    result = classify_vfr(
        avg_frame_rate="25/1",
        r_frame_rate="25/1",
        frames=[{"best_effort_timestamp_time": f"{value:.6f}"} for value in timestamps],
    )

    assert result.classification == "VFR"


def test_isolated_irregular_timestamp_is_unknown_not_cfr() -> None:
    result = classify_vfr(
        avg_frame_rate="30/1",
        r_frame_rate="30/1",
        frames=[
            {"best_effort_timestamp_time": f"{index / 30:.6f}"}
            for index in range(120)
            if index != 118
        ],
    )
    assert result.classification == "UNKNOWN"
    assert "explicit CFR validation" in result.reason


def test_probe_payload_keeps_video_and_audio_metadata() -> None:
    probe = probe_payload(
        {
            "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "12.5", "size": "100"},
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "avg_frame_rate": "30/1", "r_frame_rate": "30/1"},
                {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000"},
            ],
        },
        "clip.mp4",
    )
    assert probe.duration_seconds == 12.5
    assert probe.video_stream["codec_name"] == "h264"
    assert len(probe.audio_streams) == 1
    assert probe.frame_rate.classification == "CFR"


def test_vfr_plan_requests_audio_preserving_cfr_proxy(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("sermon_editor.media.ffmpeg.find_tool", lambda name: "ffmpeg.exe")
    probe = probe_payload(
        {
            "format": {"format_name": "matroska", "duration": "10.0"},
            "streams": [
                {
                    "codec_type": "video",
                    "avg_frame_rate": "25/1",
                    "r_frame_rate": "30/1",
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        },
        "clip.mp4",
    )
    plan = build_vfr_plan(probe, tmp_path / "preview.mp4")
    assert plan.requires_preview_proxy is True
    assert plan.requires_cfr_render is True
    assert plan.target_fps == 25.0
    assert plan.command is not None
    assert "0:a:0?" in plan.command


def test_unknown_rate_plan_keeps_cfr_safety_explicit(tmp_path) -> None:
    probe = probe_payload(
        {
            "format": {"format_name": "matroska", "duration": "10.0"},
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        },
        "unknown-rate.mkv",
    )

    plan = build_vfr_plan(probe, tmp_path / "preview.mp4")

    assert plan.classification == "UNKNOWN"
    assert plan.requires_preview_proxy is True
    assert plan.requires_cfr_render is True
    assert plan.command is None
