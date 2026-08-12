"""KEEP-range FFmpeg render planning and execution."""

from __future__ import annotations

import os
import uuid
import math
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Callable, Iterable, Sequence

from ..project.timeline import TimelineClip, TimestampMap
from ..utils.paths import sha256_file
from .ffmpeg import MediaCommandError, find_tool, run_media_command
from .validate import MediaValidation, validate_output


class RenderError(RuntimeError):
    """Raised when a safe render plan cannot be built or validated."""


@dataclass(frozen=True)
class RenderPlan:
    source_path: str
    output_path: str
    keep_ranges: tuple[tuple[float, float], ...]
    timestamp_map: TimestampMap
    video_codec: str
    audio_codec: str
    audio_bitrate: str
    target_fps: float | None
    is_vfr_source: bool
    frame_rate_classification: str
    command: tuple[str, ...]


def build_render_plan(
    source: str | Path,
    output: str | Path,
    *,
    source_duration_seconds: float,
    keep_ranges: Iterable[Sequence[float]],
    video_codec: str = "h264_nvenc",
    audio_codec: str = "aac",
    audio_bitrate: str = "192k",
    target_fps: float | None = None,
    is_vfr_source: bool = False,
    frame_rate_classification: str | None = None,
    nvenc_available: bool = True,
    allow_software_fallback: bool = False,
    fallback_video_codec: str = "libx264",
    ffmpeg_path: str | None = None,
    audio_boundary_fade_ms: int = 12,
) -> RenderPlan:
    video_codec = str(video_codec).strip().lower()
    source_path = Path(source).resolve()
    output_path = Path(output).resolve()
    same_file = source_path == output_path
    if not same_file and source_path.is_file() and output_path.is_file():
        try:
            same_file = os.path.samefile(source_path, output_path)
        except OSError as exc:
            raise RenderError(
                "Could not verify that the render output is distinct from the source video."
            ) from exc
    if same_file:
        raise RenderError("Refusing to render over the source video.")
    classification = str(
        frame_rate_classification
        if frame_rate_classification is not None
        else ("VFR" if is_vfr_source else "CFR")
    ).upper()
    if classification not in {"CFR", "VFR", "UNKNOWN"}:
        raise RenderError(f"Unsupported source frame-rate classification: {frame_rate_classification}")
    if classification == "UNKNOWN":
        # UNKNOWN is never treated as CFR.  It may only proceed through the
        # explicit normalization path, where a positive target FPS and the
        # VFR/CFR filter are both present.  Callers that do not opt into this
        # path must stop rather than guess the source cadence.
        if not is_vfr_source or target_fps is None:
            raise RenderError(
                "Refusing to render media with UNKNOWN frame-rate classification; "
                "provide a positive target FPS for explicit CFR normalization."
            )
    if is_vfr_source and (
        target_fps is None or not math.isfinite(float(target_fps)) or target_fps <= 0
    ):
        raise RenderError("VFR render requires a positive target FPS derived from probe metadata.")
    if target_fps is not None and (not math.isfinite(float(target_fps)) or target_fps <= 0):
        raise RenderError("target_fps must be a finite positive value when provided.")
    ranges = tuple((float(start), float(end)) for start, end in keep_ranges if end > start)
    if not ranges:
        raise RenderError("At least one KEEP range is required.")
    if video_codec.endswith("_nvenc") and not nvenc_available:
        if not allow_software_fallback:
            raise RenderError(
                f"Requested {video_codec}, but NVENC is not available. Choose an explicit software fallback."
            )
        video_codec = fallback_video_codec
    timestamp_map = TimestampMap.from_keep_ranges(source_duration_seconds, ranges)
    filters: list[str] = []
    concat_inputs: list[str] = []
    fade_seconds = max(0.0, audio_boundary_fade_ms / 1000.0)
    for index, (start, end) in enumerate(ranges):
        duration = end - start
        filters.append(
            f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[v{index}]"
        )
        audio_filter = (
            f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS"
        )
        if fade_seconds > 0 and duration > 2 * fade_seconds:
            audio_filter += (
                f",afade=t=in:st=0:d={fade_seconds:.6f}"
                f",afade=t=out:st={duration - fade_seconds:.6f}:d={fade_seconds:.6f}"
            )
        filters.append(f"{audio_filter}[a{index}]")
        concat_inputs.extend((f"[v{index}]", f"[a{index}]"))
    filters.append("".join(concat_inputs) + f"concat=n={len(ranges)}:v=1:a=1[vout][aout]")
    if target_fps is not None and is_vfr_source:
        filters.append(f"[vout]fps={target_fps:g}[vfinal]")
        video_map = "[vfinal]"
    else:
        video_map = "[vout]"
    filter_complex = ";".join(filters)
    ffmpeg = ffmpeg_path or find_tool("ffmpeg")
    command: list[str] = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_path),
        "-filter_complex",
        filter_complex,
        "-map",
        video_map,
        "-map",
        "[aout]",
        "-c:v",
        video_codec,
        "-c:a",
        audio_codec,
        "-b:a",
        audio_bitrate,
        "-progress",
        "pipe:1",
        "-nostats",
    ]
    if is_vfr_source and target_fps is not None:
        command.extend(("-fps_mode", "cfr", "-r", f"{target_fps:g}"))
    command.append(str(output_path))
    return RenderPlan(
        source_path=str(source_path),
        output_path=str(output_path),
        keep_ranges=ranges,
        timestamp_map=timestamp_map,
        video_codec=video_codec,
        audio_codec=audio_codec,
        audio_bitrate=audio_bitrate,
        target_fps=target_fps,
        is_vfr_source=is_vfr_source,
        frame_rate_classification=classification,
        command=tuple(command),
    )


def execute_render(
    plan: RenderPlan,
    *,
    source_sha256_before: str | None = None,
    cancel_event: Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> MediaValidation:
    output = Path(plan.output_path).resolve()
    source = Path(plan.source_path).resolve()
    same_file = output == source
    if not same_file and output.is_file() and source.is_file():
        try:
            same_file = os.path.samefile(output, source)
        except OSError as exc:
            raise RenderError(
                "Could not verify that the render output is distinct from the source video."
            ) from exc
    if same_file:
        raise RenderError("Refusing to execute a render over the source video.")
    if source_sha256_before is None:
        source_sha256_before = sha256_file(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(
        f".{output.stem}.rendering-{uuid.uuid4().hex}{output.suffix or '.mp4'}"
    )
    if not plan.command or Path(plan.command[-1]).resolve() != output:
        raise RenderError("Render plan output does not match its command output.")
    temporary_plan = replace(
        plan,
        output_path=str(temporary_output),
        command=(*plan.command[:-1], str(temporary_output)),
    )
    try:
        def on_line(line: str) -> None:
            if progress_callback is None or not line.startswith("out_time_ms="):
                return
            try:
                elapsed_seconds = float(line.split("=", 1)[1]) / 1_000_000.0
                duration = max(plan.timestamp_map.edited_duration, 1e-6)
                progress_callback(max(0.0, min(1.0, elapsed_seconds / duration)))
            except (IndexError, TypeError, ValueError):
                return

        run_media_command(
            temporary_plan.command,
            timeout=3600.0,
            cancel_event=cancel_event,
            line_callback=on_line if progress_callback is not None else None,
        )
    except MediaCommandError as exc:
        try:
            temporary_output.unlink(missing_ok=True)
        except OSError:
            pass
        raise RenderError(str(exc)) from exc
    try:
        validation = validate_output(
            temporary_output,
            expected_duration_seconds=plan.timestamp_map.edited_duration,
            source=source,
            source_sha256_before=source_sha256_before,
            require_cfr=plan.is_vfr_source,
        )
        if not validation.valid:
            raise RenderError("Rendered output failed validation: " + "; ".join(validation.errors))

        # Keep an existing successful output recoverable across both the
        # replacement and the final-path validation. This matters on Windows:
        # an atomic replace itself can succeed while a subsequent probe still
        # reports a malformed final artifact.
        previous_output: Path | None = None
        replaced = False
        try:
            if output.is_file():
                previous_output = output.with_name(
                    f".{output.stem}.previous-{uuid.uuid4().hex}{output.suffix or '.mp4'}"
                )
                os.replace(output, previous_output)
            os.replace(temporary_output, output)
            replaced = True
            final_validation = validate_output(
                output,
                expected_duration_seconds=plan.timestamp_map.edited_duration,
                source=source,
                source_sha256_before=source_sha256_before,
                require_cfr=plan.is_vfr_source,
            )
            if not final_validation.valid:
                raise RenderError(
                    "Final rendered output failed validation: " + "; ".join(final_validation.errors)
                )
        except Exception as exc:
            if replaced:
                try:
                    output.unlink(missing_ok=True)
                except OSError:
                    pass
            if previous_output is not None and previous_output.is_file():
                try:
                    os.replace(previous_output, output)
                except OSError as restore_error:
                    raise RenderError(
                        f"Render failed and the previous output could not be restored: {previous_output}"
                    ) from restore_error
            raise
        else:
            if previous_output is not None:
                try:
                    previous_output.unlink(missing_ok=True)
                except OSError:
                    # The new output is valid; retaining a generated backup is
                    # safer than treating cleanup failure as a render failure.
                    pass
        if progress_callback is not None:
            progress_callback(1.0)
        return final_validation
    finally:
        # This only targets the private, generated temporary file. A prior
        # successful output is deliberately left untouched on failure/cancel.
        try:
            temporary_output.unlink(missing_ok=True)
        except OSError:
            pass
