from __future__ import annotations

import sys
import time
import wave
from threading import Event, Thread

import pytest
from pathlib import Path

from sermon_editor.media.ffmpeg import (
    MediaCommandError,
    build_cfr_preview_command,
    run_media_command,
    run_media_command_atomic,
)


def test_cfr_preview_command_is_unicode_safe_and_does_not_use_shell() -> None:
    command = build_cfr_preview_command(
        "C:/원본/설교 영상.mp4",
        "C:/원본/설교 영상.sermonedit/cache/preview.mp4",
        fps=29.97,
        codec="h264_nvenc",
        ffmpeg_path="C:/FFmpeg/ffmpeg.exe",
    )
    assert command[0].endswith("ffmpeg.exe")
    assert Path(command[5]).name == "설교 영상.mp4"
    assert "fps=29.97" in command
    assert "-i" in command
    assert "0:a:0?" in command
    assert "-an" not in command


def test_generated_output_cannot_equal_source() -> None:
    with pytest.raises(MediaCommandError):
        build_cfr_preview_command("clip.mp4", "clip.mp4", fps=30, codec="libx264", ffmpeg_path="ffmpeg")


def test_hardlink_output_is_treated_as_source(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    alias = tmp_path / "alias.mp4"
    source.write_bytes(b"source")
    try:
        alias.hardlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("hardlinks are unavailable on this filesystem")

    with pytest.raises(MediaCommandError, match="source video"):
        build_cfr_preview_command(source, alias, fps=30, codec="libx264", ffmpeg_path="ffmpeg")


def test_media_command_cancellation_terminates_child_process() -> None:
    cancel = Event()
    errors: list[MediaCommandError] = []

    def run() -> None:
        try:
            run_media_command(
                (sys.executable, "-c", "import time; time.sleep(5)"),
                timeout=10.0,
                cancel_event=cancel,
            )
        except MediaCommandError as exc:
            errors.append(exc)

    worker = Thread(target=run)
    worker.start()
    time.sleep(0.2)
    cancel.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert errors and "canceled" in str(errors[0]).lower()


def test_atomic_media_command_preserves_previous_output_on_failure(tmp_path, monkeypatch) -> None:
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"previous-valid-output")
    command = ("ffmpeg.exe", "-y", str(output))

    def fail(*args, **kwargs):
        raise MediaCommandError("fixture failure")

    monkeypatch.setattr("sermon_editor.media.ffmpeg.run_media_command", fail)
    with pytest.raises(MediaCommandError, match="fixture failure"):
        run_media_command_atomic(command, output)

    assert output.read_bytes() == b"previous-valid-output"
    assert not list(tmp_path.glob(".preview.generating-*.mp4"))


def test_atomic_media_command_replaces_output_only_after_success(tmp_path, monkeypatch) -> None:
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"previous-valid-output")
    command = ("ffmpeg.exe", "-y", str(output))

    def succeed(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"new-output")
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("sermon_editor.media.ffmpeg.run_media_command", succeed)
    result = run_media_command_atomic(command, output)

    assert result.argv == command
    assert output.read_bytes() == b"new-output"


def test_atomic_media_command_validator_preserves_previous_output(tmp_path, monkeypatch) -> None:
    output = tmp_path / "preview.mp4"
    output.write_bytes(b"previous-valid-output")
    command = ("ffmpeg.exe", "-y", str(output))

    def succeed(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"invalid-output")
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    def reject(_candidate: Path) -> None:
        raise RuntimeError("candidate rejected")

    monkeypatch.setattr("sermon_editor.media.ffmpeg.run_media_command", succeed)
    with pytest.raises(RuntimeError, match="candidate rejected"):
        run_media_command_atomic(command, output, validator=reject)

    assert output.read_bytes() == b"previous-valid-output"
    assert not list(tmp_path.glob(".preview.generating-*.mp4"))


def test_analysis_audio_rejects_invalid_candidate_before_replacement(tmp_path, monkeypatch) -> None:
    from sermon_editor.media.ffmpeg import extract_analysis_audio

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    output = tmp_path / "analysis.wav"
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48_000)
        handle.writeframes(b"\x00\x00" * 10)
    previous = output.read_bytes()

    def fake_run(argv, **kwargs):
        Path(argv[-1]).write_bytes(b"not-a-wav")
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("sermon_editor.media.ffmpeg.find_tool", lambda _name: "ffmpeg")
    monkeypatch.setattr("sermon_editor.media.ffmpeg.run_media_command", fake_run)

    with pytest.raises(MediaCommandError, match="valid WAV"):
        extract_analysis_audio(source, output)

    assert output.read_bytes() == previous
