from __future__ import annotations

import json
from pathlib import Path

import pytest

from sermon_editor.media.ffmpeg import MediaCommandError
from sermon_editor.media.render import RenderError, build_render_plan
from sermon_editor.media.render import execute_render
from sermon_editor.media.validate import MediaValidation, validate_output


def test_nvenc_render_plan_contains_trim_concat_and_cfr_filter() -> None:
    plan = build_render_plan(
        "C:/source.mp4",
        "C:/project/output.mp4",
        source_duration_seconds=10.0,
        keep_ranges=[(0.0, 2.0), (3.0, 10.0)],
        target_fps=29.97,
        is_vfr_source=True,
        nvenc_available=True,
        ffmpeg_path="C:/ffmpeg.exe",
    )
    assert plan.video_codec == "h264_nvenc"
    command_text = " ".join(plan.command)
    assert "trim=start=0.000000:end=2.000000" in command_text
    assert "concat=n=2:v=1:a=1" in command_text
    assert "fps=29.97" in command_text
    assert "-fps_mode" in plan.command


def test_optional_hevc_and_av1_codecs_are_preserved_in_render_command() -> None:
    for codec in ("hevc_nvenc", "av1_nvenc"):
        plan = build_render_plan(
            "C:/source.mp4",
            f"C:/project/{codec}.mp4",
            source_duration_seconds=2.0,
            keep_ranges=[(0.0, 2.0)],
            video_codec=codec,
            nvenc_available=True,
            ffmpeg_path="C:/ffmpeg.exe",
        )
        assert plan.video_codec == codec
        assert plan.command[plan.command.index("-c:v") + 1] == codec


def test_nvenc_failure_is_not_silent() -> None:
    with pytest.raises(RenderError, match="NVENC"):
        build_render_plan(
            "source.mp4",
            "output.mp4",
            source_duration_seconds=2.0,
            keep_ranges=[(0, 2)],
            nvenc_available=False,
            ffmpeg_path="ffmpeg",
        )


def test_vfr_render_requires_target_fps() -> None:
    with pytest.raises(RenderError, match="target FPS"):
        build_render_plan(
            "source.mp4",
            "output.mp4",
            source_duration_seconds=2.0,
            keep_ranges=[(0.0, 2.0)],
            is_vfr_source=True,
            target_fps=None,
            ffmpeg_path="ffmpeg",
        )


def test_unknown_frame_rate_is_never_treated_as_cfr() -> None:
    with pytest.raises(RenderError, match="UNKNOWN frame-rate"):
        build_render_plan(
            "source.mp4",
            "output.mp4",
            source_duration_seconds=2.0,
            keep_ranges=[(0.0, 2.0)],
            frame_rate_classification="UNKNOWN",
            ffmpeg_path="ffmpeg",
        )


def test_unknown_frame_rate_can_only_use_explicit_cfr_normalization() -> None:
    plan = build_render_plan(
        "source.mp4",
        "output.mp4",
        source_duration_seconds=2.0,
        keep_ranges=[(0.0, 2.0)],
        frame_rate_classification="UNKNOWN",
        is_vfr_source=True,
        target_fps=30.0,
        ffmpeg_path="ffmpeg",
    )
    assert plan.frame_rate_classification == "UNKNOWN"
    assert "fps=30" in " ".join(plan.command)


def test_vfr_render_rejects_nonfinite_target_fps() -> None:
    with pytest.raises(RenderError, match="target FPS"):
        build_render_plan(
            "source.mp4",
            "output.mp4",
            source_duration_seconds=2.0,
            keep_ranges=[(0.0, 2.0)],
            is_vfr_source=True,
            target_fps=float("nan"),
            ffmpeg_path="ffmpeg",
        )


def test_failed_render_preserves_existing_output_and_cleans_private_temp(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "edited.mp4"
    output.write_bytes(b"previous-valid-output")
    plan = build_render_plan(
        source,
        output,
        source_duration_seconds=2.0,
        keep_ranges=[(0.0, 2.0)],
        nvenc_available=True,
        ffmpeg_path="ffmpeg",
    )

    def fail(*args, **kwargs):
        raise MediaCommandError("fixture render failure")

    monkeypatch.setattr("sermon_editor.media.render.run_media_command", fail)
    with pytest.raises(RenderError, match="fixture render failure"):
        execute_render(plan)

    assert output.read_bytes() == b"previous-valid-output"
    assert not list(tmp_path.glob(".edited.rendering-*.mp4"))


def test_execute_render_rejects_manually_constructed_source_output_plan(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    plan = build_render_plan(
        source,
        tmp_path / "output.mp4",
        source_duration_seconds=2.0,
        keep_ranges=[(0.0, 2.0)],
        nvenc_available=True,
        ffmpeg_path="ffmpeg",
    )
    unsafe = plan.__class__(
        **{
            **plan.__dict__,
            "output_path": str(source),
            "command": (*plan.command[:-1], str(source)),
        }
    )

    with pytest.raises(RenderError, match="over the source"):
        execute_render(unsafe)


def test_final_path_validation_failure_restores_previous_output(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "edited.mp4"
    previous = b"previous-valid-output"
    output.write_bytes(previous)
    plan = build_render_plan(
        source,
        output,
        source_duration_seconds=2.0,
        keep_ranges=[(0.0, 2.0)],
        nvenc_available=True,
        ffmpeg_path="ffmpeg",
    )

    def fake_run(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"new-render")

    validation_calls = []

    def fake_validate(path, **kwargs):
        validation_calls.append(Path(path))
        if Path(path).name.startswith(".edited.rendering-"):
            return MediaValidation(
                str(path), True, 2.0, 2.0, 2.0, True, True, 0.0, 2.0, True, ()
            )
        return MediaValidation(
            str(path), False, 2.0, 2.0, 2.0, True, True, 0.0, 2.0, True, ("post-replace probe failure",)
        )

    monkeypatch.setattr("sermon_editor.media.render.run_media_command", fake_run)
    monkeypatch.setattr("sermon_editor.media.render.validate_output", fake_validate)

    with pytest.raises(RenderError, match="post-replace probe failure"):
        execute_render(plan)

    assert output.read_bytes() == previous
    assert len(validation_calls) == 2
    assert not list(tmp_path.glob(".edited.previous-*.mp4"))


def test_require_cfr_samples_timestamps_even_when_rate_metadata_is_missing(tmp_path, monkeypatch) -> None:
    output = tmp_path / "output.mp4"
    output.write_bytes(b"fixture")

    def fake_probe(argv, **kwargs):
        if any("stream=codec_type" in str(item) for item in argv):
            payload = {
                "format": {"duration": "1.0"},
                "streams": [
                    {"codec_type": "video", "duration": "1.0"},
                    {"codec_type": "audio", "duration": "1.0"},
                ],
            }
        else:
            payload = {
                "frames": [
                    {"best_effort_timestamp_time": "0.00"},
                    {"best_effort_timestamp_time": "0.04"},
                    {"best_effort_timestamp_time": "0.12"},
                ]
            }
        return type("Result", (), {"returncode": 0, "stdout": json.dumps(payload), "stderr": ""})()

    monkeypatch.setattr("sermon_editor.media.validate.find_tool", lambda _name: "ffprobe")
    monkeypatch.setattr("sermon_editor.media.validate.run_media_command", fake_probe)

    result = validate_output(output, require_cfr=True)

    assert result.valid is False
    assert any("VFR output detected from sampled" in error for error in result.errors)
