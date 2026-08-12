"""Safe FFmpeg/ffprobe command helpers.

All commands use argument arrays, never a shell string. Generated files are
required to live outside the source path so a render or extraction cannot
silently overwrite the user's recording.
"""

from __future__ import annotations

import shutil
import os
import math
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from typing import Callable, Sequence


class MediaCommandError(RuntimeError):
    """Raised when an explicitly requested media command fails."""


@dataclass(frozen=True)
class MediaCommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


def find_tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaCommandError(f"Required executable was not found on PATH: {name}")
    return path


def run_media_command(
    argv: Sequence[str],
    *,
    timeout: float = 120.0,
    check: bool = True,
    cancel_event: Event | None = None,
    line_callback: Callable[[str], None] | None = None,
) -> MediaCommandResult:
    normalized = tuple(str(item) for item in argv)
    try:
        if cancel_event is None and line_callback is None:
            completed = subprocess.run(
                normalized,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
                shell=False,
            )
            stdout, stderr, returncode = completed.stdout, completed.stderr, completed.returncode
        else:
            process = subprocess.Popen(
                normalized,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
            )
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            def drain(stream, target: list[str], callback: Callable[[str], None] | None = None) -> None:
                for line in iter(stream.readline, ""):
                    target.append(line)
                    if callback:
                        callback(line.rstrip("\r\n"))
                stream.close()

            stdout_thread = Thread(target=drain, args=(process.stdout, stdout_lines, line_callback), daemon=True)
            stderr_thread = Thread(target=drain, args=(process.stderr, stderr_lines), daemon=True)
            stdout_thread.start()
            stderr_thread.start()
            started = time.monotonic()
            canceled = False
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    canceled = True
                    process.terminate()
                    break
                if time.monotonic() - started > timeout:
                    process.terminate()
                    try:
                        process.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5.0)
                    stdout_thread.join(timeout=5.0)
                    stderr_thread.join(timeout=5.0)
                    raise MediaCommandError(f"Media command timed out after {timeout}s: {' '.join(normalized)}")
                time.sleep(0.05)
            if canceled:
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
                stdout_thread.join(timeout=5.0)
                stderr_thread.join(timeout=5.0)
                raise MediaCommandError(f"Media command canceled: {' '.join(normalized)}")
            returncode = process.wait()
            stdout_thread.join(timeout=5.0)
            stderr_thread.join(timeout=5.0)
            stdout, stderr = "".join(stdout_lines), "".join(stderr_lines)
    except (OSError, subprocess.SubprocessError) as exc:
        raise MediaCommandError(f"Could not run {' '.join(normalized)}: {exc}") from exc

    result = MediaCommandResult(
        argv=normalized,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise MediaCommandError(f"Media command failed: {' '.join(normalized)}\n{detail}")
    return result


def run_media_command_atomic(
    argv: Sequence[str],
    output: str | Path,
    *,
    timeout: float = 120.0,
    cancel_event: Event | None = None,
    line_callback: Callable[[str], None] | None = None,
    validator: Callable[[Path], None] | None = None,
) -> MediaCommandResult:
    """Run a generated-media command through a private temporary output.

    The output path must be the final command argument. A failed or canceled
    command therefore cannot destroy a previously valid generated artifact.
    The source file remains outside this helper's write scope.
    """

    normalized = tuple(str(item) for item in argv)
    output_path = Path(output).resolve()
    if not normalized or Path(normalized[-1]).resolve() != output_path:
        raise MediaCommandError("Atomic media output must match the command's final argument.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(
        f".{output_path.stem}.generating-{uuid.uuid4().hex}{output_path.suffix or '.tmp'}"
    )
    temporary_command = (*normalized[:-1], str(temporary_output))
    try:
        result = run_media_command(
            temporary_command,
            timeout=timeout,
            cancel_event=cancel_event,
            line_callback=line_callback,
        )
        if not temporary_output.is_file() or temporary_output.stat().st_size == 0:
            raise MediaCommandError(
                f"Media command reported success but output is missing or empty: {temporary_output}"
            )
        if validator is not None:
            validator(temporary_output)
        os.replace(temporary_output, output_path)
        return MediaCommandResult(
            argv=normalized,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    finally:
        try:
            temporary_output.unlink(missing_ok=True)
        except OSError:
            pass


def _assert_generated_output_not_source(source: str | Path, output: str | Path) -> None:
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    same_file = source_path == output_path
    if not same_file and source_path.is_file() and output_path.is_file():
        try:
            same_file = os.path.samefile(source_path, output_path)
        except OSError as exc:
            raise MediaCommandError(
                "Could not verify that the generated output is distinct from the source video."
            ) from exc
    if same_file:
        raise MediaCommandError("Refusing to write a generated media artifact over the source video.")


def extract_analysis_audio(
    source: str | Path,
    output: str | Path,
    *,
    sample_rate: int = 48_000,
    ffmpeg_path: str | None = None,
) -> MediaCommandResult:
    """Extract mono PCM analysis audio into a project cache path."""

    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    if not source_path.is_file():
        raise MediaCommandError(f"Source media does not exist: {source_path}")
    _assert_generated_output_not_source(source_path, output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_path or find_tool("ffmpeg")
    argv = (
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    )
    def validate_pcm_candidate(candidate: Path) -> None:
        try:
            with wave.open(str(candidate), "rb") as handle:
                if (
                    handle.getnchannels() != 1
                    or handle.getsampwidth() != 2
                    or handle.getframerate() != sample_rate
                    or handle.getnframes() <= 0
                ):
                    raise MediaCommandError(
                        "Analysis audio candidate is not non-empty mono PCM16 at the requested sample rate."
                    )
        except (OSError, wave.Error) as exc:
            raise MediaCommandError(f"Analysis audio candidate is not a valid WAV: {candidate}") from exc

    return run_media_command_atomic(argv, output_path, validator=validate_pcm_candidate)


def build_cfr_preview_command(
    source: str | Path,
    output: str | Path,
    *,
    fps: float,
    codec: str,
    ffmpeg_path: str | None = None,
) -> tuple[str, ...]:
    """Build an explicit CFR preview command with the first audio track."""

    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    _assert_generated_output_not_source(source_path, output_path)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    ffmpeg = ffmpeg_path or find_tool("ffmpeg")
    return (
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        f"fps={fps:g}",
        "-c:v",
        codec,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_path),
    )
