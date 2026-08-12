"""Post-render media validation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils.paths import sha256_file
from .ffmpeg import MediaCommandError, find_tool, run_media_command


@dataclass(frozen=True)
class MediaValidation:
    output_path: str
    valid: bool
    duration_seconds: float | None
    video_duration_seconds: float | None
    audio_duration_seconds: float | None
    has_video: bool
    has_audio: bool
    av_delta_seconds: float | None
    expected_duration_seconds: float | None
    source_unchanged: bool | None
    errors: tuple[str, ...]


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _rate(value: Any) -> float | None:
    try:
        raw = str(value or "").strip()
        if not raw or raw in {"0/0", "N/A"}:
            return None
        if "/" in raw:
            numerator, denominator = raw.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return None
            return float(numerator) / denominator_value
        result = float(raw)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _observed_frame_intervals(
    ffprobe: str,
    output_path: Path,
    duration_seconds: float | None,
) -> tuple[float, ...]:
    """Sample output timestamps so CFR validation is not metadata-only."""

    duration = max(0.0, float(duration_seconds or 0.0))
    starts = [0.0]
    if duration > 8.0:
        starts.extend((duration * 0.5, max(0.0, duration - 8.0)))
    intervals: list[float] = []
    for start in dict.fromkeys(round(value, 3) for value in starts):
        interval = "%+#240" if start == 0.0 else f"{start:.3f}%+#240"
        sampled = run_media_command(
            (
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                interval,
                "-show_entries",
                "frame=best_effort_timestamp_time,pkt_pts_time",
                "-of",
                "json",
                str(output_path),
            ),
            check=False,
        )
        if sampled.returncode != 0:
            continue
        try:
            payload = json.loads(sampled.stdout)
        except json.JSONDecodeError:
            continue
        timestamps: list[float] = []
        for frame in payload.get("frames", []) if isinstance(payload, dict) else []:
            if not isinstance(frame, dict):
                continue
            timestamp = frame.get("best_effort_timestamp_time")
            if timestamp is None:
                timestamp = frame.get("pkt_pts_time")
            parsed = _float(timestamp)
            if parsed is not None:
                timestamps.append(parsed)
        # ffprobe's bounded packet count can omit a frame at the final seek
        # boundary. Ignore a few tail transitions; the beginning and middle
        # of each sample remain authoritative for CFR detection.
        deltas = [
            current - previous
            for previous, current in zip(timestamps, timestamps[1:])
            if current - previous > 1e-6
        ]
        if len(deltas) > 5:
            deltas = deltas[:-5]
        for delta in deltas:
            if not any(abs(delta - existing) <= 0.0005 for existing in intervals):
                intervals.append(delta)
    return tuple(intervals)


def validate_output(
    output: str | Path,
    *,
    expected_duration_seconds: float | None = None,
    source: str | Path | None = None,
    source_sha256_before: str | None = None,
    ffprobe_path: str | None = None,
    duration_tolerance_seconds: float = 0.15,
    av_tolerance_seconds: float = 0.15,
    require_cfr: bool = False,
) -> MediaValidation:
    output_path = Path(output).resolve()
    errors: list[str] = []
    if not output_path.is_file() or output_path.stat().st_size == 0:
        return MediaValidation(
            str(output_path),
            False,
            None,
            None,
            None,
            False,
            False,
            None,
            expected_duration_seconds,
            None,
            ("Output file is missing or empty.",),
        )
    ffprobe = ffprobe_path or find_tool("ffprobe")
    result = run_media_command(
        (
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,duration,start_time,avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            str(output_path),
        ),
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        return MediaValidation(
            str(output_path),
            False,
            None,
            None,
            None,
            False,
            False,
            None,
            expected_duration_seconds,
            None,
            (f"ffprobe failed: {detail}",),
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        return MediaValidation(
            str(output_path),
            False,
            None,
            None,
            None,
            False,
            False,
            None,
            expected_duration_seconds,
            None,
            (f"ffprobe returned invalid JSON: {exc}",),
        )
    format_duration = _float(payload.get("format", {}).get("duration"))
    video_duration = None
    audio_duration = None
    video_start = None
    audio_start = None
    video_average_rate = None
    video_nominal_rate = None
    for stream in payload.get("streams", []):
        if not isinstance(stream, dict):
            continue
        duration = _float(stream.get("duration"))
        if stream.get("codec_type") == "video":
            video_duration = duration
            video_start = _float(stream.get("start_time"))
            video_average_rate = _rate(stream.get("avg_frame_rate"))
            video_nominal_rate = _rate(stream.get("r_frame_rate"))
        elif stream.get("codec_type") == "audio":
            audio_duration = duration
            audio_start = _float(stream.get("start_time"))
    has_video = video_duration is not None or any(
        isinstance(stream, dict) and stream.get("codec_type") == "video" for stream in payload.get("streams", [])
    )
    has_audio = audio_duration is not None or any(
        isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in payload.get("streams", [])
    )
    av_delta = abs(video_duration - audio_duration) if video_duration is not None and audio_duration is not None else None
    if not has_video:
        errors.append("Output has no video stream.")
    elif video_duration is None:
        errors.append("Video stream duration is unavailable; A/V validation is incomplete.")
    if not has_audio:
        errors.append("Output has no audio stream.")
    elif audio_duration is None:
        errors.append("Audio stream duration is unavailable; A/V validation is incomplete.")
    if format_duration is None:
        errors.append("Output format duration is unavailable; duration validation is incomplete.")
    if expected_duration_seconds is not None and (
        format_duration is None or abs(format_duration - expected_duration_seconds) > duration_tolerance_seconds
    ):
        errors.append(
            f"Output duration {format_duration} does not match expected {expected_duration_seconds}."
        )
    if av_delta is not None and av_delta > av_tolerance_seconds:
        errors.append(f"A/V duration delta {av_delta:.3f}s exceeds tolerance {av_tolerance_seconds:.3f}s.")
    if video_start is not None and audio_start is not None and abs(video_start - audio_start) > av_tolerance_seconds:
        errors.append(
            f"A/V start-time delta {abs(video_start - audio_start):.3f}s exceeds tolerance {av_tolerance_seconds:.3f}s."
        )
    if require_cfr and has_video:
        if (
            video_average_rate is not None
            and video_nominal_rate is not None
            and abs(video_average_rate - video_nominal_rate)
            > max(0.01, video_nominal_rate * 0.001)
        ):
            errors.append(
                f"VFR output detected: average={video_average_rate:g}, nominal={video_nominal_rate:g}."
            )
        observed = _observed_frame_intervals(ffprobe, output_path, format_duration)
        if len(observed) > 1:
            errors.append("VFR output detected from sampled frame timestamps.")
    source_unchanged = None
    if source is not None and source_sha256_before is not None:
        source_path = Path(source).resolve()
        source_unchanged = source_path.is_file() and sha256_file(source_path) == source_sha256_before
        if not source_unchanged:
            errors.append("Source checksum changed during render.")
    return MediaValidation(
        str(output_path),
        not errors,
        format_duration,
        video_duration,
        audio_duration,
        has_video,
        has_audio,
        av_delta,
        expected_duration_seconds,
        source_unchanged,
        tuple(errors),
    )
