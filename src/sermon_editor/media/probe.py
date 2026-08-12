"""ffprobe metadata and time-base/VFR classification."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping

from .ffmpeg import MediaCommandError, find_tool, run_media_command


def parse_rate(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    raw = str(value).strip()
    if not raw or raw in {"0/0", "N/A", "nan"}:
        return None
    try:
        if "/" in raw:
            numerator, denominator = raw.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0 or not math.isfinite(denominator_value):
                return None
            result = float(numerator) / denominator_value
            return result if math.isfinite(result) else None
        result = float(raw)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@dataclass(frozen=True)
class VFRInfo:
    classification: str
    reason: str
    nominal_fps: float | None = None
    average_fps: float | None = None
    observed_frame_intervals: tuple[float, ...] = ()

    @property
    def is_vfr(self) -> bool:
        return self.classification == "VFR"


@dataclass(frozen=True)
class MediaProbe:
    source_path: str
    format_name: str | None
    duration_seconds: float | None
    size_bytes: int | None
    streams: tuple[dict[str, Any], ...]
    video_stream: dict[str, Any] | None
    audio_streams: tuple[dict[str, Any], ...]
    frame_rate: VFRInfo
    raw: dict[str, Any] = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["frame_rate"] = asdict(self.frame_rate)
        return value


def _interval_values(
    frames: Iterable[Mapping[str, Any]],
    *,
    maximum_interval: float | None = None,
    expected_interval: float | None = None,
) -> tuple[float, ...]:
    frame_list = tuple(frames)
    has_sample_window_metadata = any(
        frame.get("_sermon_editor_sample_window") is not None for frame in frame_list
    )
    timestamps: list[tuple[float, object | None]] = []
    for frame in frame_list:
        timestamp_value = frame.get("best_effort_timestamp_time")
        if timestamp_value is None:
            timestamp_value = frame.get("pkt_pts_time")
        timestamp = _safe_float(timestamp_value)
        if timestamp is not None:
            timestamps.append((timestamp, frame.get("_sermon_editor_sample_window")))
    # ffprobe may provide several disjoint read windows. Sort before looking
    # at deltas, then ignore artificial gaps between windows when metadata
    # gives us a plausible maximum real frame interval.
    timestamps.sort(key=lambda item: item[0])
    intervals: list[float] = []
    for index, ((previous, previous_window), (current, current_window)) in enumerate(
        zip(timestamps, timestamps[1:])
    ):
        delta = current - previous
        crosses_sample_window = (
            previous_window is not None
            and current_window is not None
            and previous_window != current_window
        )
        if delta <= 1e-6 or not math.isfinite(delta):
            continue
        # When probe frames carry explicit disjoint-window markers, the
        # transition between windows is never evidence about cadence. A CFR
        # stream can otherwise look VFR when the bounded read starts one frame
        # late and creates a double-length interval at the window tail. Ignore
        # only that expected 2x boundary artifact; an arbitrary irregular
        # interval at a window tail remains evidence and is kept for the
        # UNKNOWN/VFR safety decision.
        if has_sample_window_metadata:
            next_window = timestamps[index + 2][1] if index + 2 < len(timestamps) else None
            ends_sample_window = current_window is not None and (
                next_window is None or next_window != current_window
            )
            boundary_artifact = (
                ends_sample_window
                and expected_interval is not None
                and abs(delta - 2.0 * expected_interval)
                <= max(0.0005, expected_interval * 0.02)
            )
            if not crosses_sample_window and not boundary_artifact:
                intervals.append(delta)
            continue
        # Payloads assembled by callers/tests may not carry window markers.
        # Retain the historical guard that drops implausibly large gaps that
        # are likely separate sampling windows, while keeping normal VFR
        # cadence changes visible.
        if maximum_interval is None or delta <= maximum_interval:
            intervals.append(delta)
    return tuple(intervals)


def _unique_intervals(intervals: Iterable[float]) -> tuple[float, ...]:
    unique: list[float] = []
    for interval in intervals:
        if not any(abs(interval - existing) <= 0.0005 for existing in unique):
            unique.append(interval)
    return tuple(unique)


def _interval_counts(intervals: Iterable[float]) -> tuple[tuple[float, int], ...]:
    grouped: list[list[float | int]] = []
    for interval in intervals:
        match = next((item for item in grouped if abs(interval - float(item[0])) <= 0.0005), None)
        if match is None:
            grouped.append([interval, 1])
        else:
            match[1] = int(match[1]) + 1
    return tuple((float(interval), int(count)) for interval, count in grouped)


def classify_vfr(
    *,
    avg_frame_rate: str | int | float | None,
    r_frame_rate: str | int | float | None,
    frames: Iterable[Mapping[str, Any]] = (),
    video_stream_present: bool = True,
) -> VFRInfo:
    """Classify from metadata first, then observed timestamps when available."""

    if not video_stream_present:
        return VFRInfo("UNKNOWN", "No video stream was present.")
    average = parse_rate(avg_frame_rate)
    nominal = parse_rate(r_frame_rate)
    expected_rate = average or nominal
    # Keep real dropped-frame/paused intervals visible, while rejecting the
    # multi-second gaps introduced by the separate ffprobe sample windows.
    maximum_interval = max(1.0, 4.0 / expected_rate) if expected_rate and expected_rate > 0 else None
    expected_interval = 1.0 / expected_rate if expected_rate and expected_rate > 0 else None
    interval_values = _interval_values(
        frames,
        maximum_interval=maximum_interval,
        expected_interval=expected_interval,
    )
    observed = _unique_intervals(interval_values)
    interval_counts = _interval_counts(interval_values)
    if len(observed) > 1:
        tolerance = max(0.01, nominal * 0.001) if nominal and nominal > 0 else 0.01
        if average is not None and nominal is not None and average > 0 and nominal > 0:
            if abs(average - nominal) > tolerance:
                return VFRInfo(
                    "VFR",
                    "Average and nominal frame rates differ beyond tolerance.",
                    nominal,
                    average,
                    observed,
                )
        # ffprobe's bounded read windows can end on a packet boundary and
        # create one apparent double-length interval in an otherwise CFR
        # stream. Require repeated irregularity in a normal-sized sample;
        # keep very short direct samples sensitive enough for unit/fixture use.
        short_sample = len(interval_values) <= 4
        interval_tolerance = max(0.0005, (expected_interval or 0.0) * 0.01)
        irregular_count = sum(
            count
            for interval, count in interval_counts
            if expected_interval is None or abs(interval - expected_interval) > interval_tolerance
        )
        # A single dropped-frame-sized gap in a long bounded sample is not
        # enough evidence to call a stream VFR, but it is also not enough
        # evidence to certify CFR. Keep the classification UNKNOWN so a real
        # sparse VFR cadence is never silently normalized as CFR. Two or more
        # irregular frames, or any irregularity in a very short direct sample,
        # are evidence of a real variable cadence. This also catches
        # alternating VFR intervals whose normal and irregular groups have
        # equal counts.
        repeated_irregularity = irregular_count >= 2
        if not short_sample and not repeated_irregularity:
            return VFRInfo(
                "UNKNOWN",
                "Frame-rate metadata is consistent, but an isolated irregular timestamp needs explicit CFR validation.",
                nominal,
                average,
                observed,
            )
        return VFRInfo(
            "VFR",
            "Observed frame timestamp intervals are not constant.",
            nominal,
            average,
            observed,
        )
    if average is None or nominal is None or average <= 0 or nominal <= 0:
        return VFRInfo("UNKNOWN", "Frame-rate metadata was incomplete.", nominal, average, observed)
    tolerance = max(0.01, nominal * 0.001)
    if abs(average - nominal) > tolerance:
        return VFRInfo(
            "VFR",
            "Average and nominal frame rates differ beyond tolerance.",
            nominal,
            average,
            observed,
        )
    return VFRInfo("CFR", "Frame-rate metadata is consistent.", nominal, average, observed)


def probe_payload(payload: Mapping[str, Any], source_path: str | Path) -> MediaProbe:
    streams_raw = payload.get("streams")
    streams = tuple(item for item in streams_raw if isinstance(item, dict)) if isinstance(streams_raw, list) else ()
    video = next((item for item in streams if item.get("codec_type") == "video"), None)
    audio = tuple(item for item in streams if item.get("codec_type") == "audio")
    format_raw = payload.get("format") if isinstance(payload.get("format"), dict) else {}
    frames = payload.get("frames") if isinstance(payload.get("frames"), list) else ()
    frame_rate = classify_vfr(
        avg_frame_rate=video.get("avg_frame_rate") if video else None,
        r_frame_rate=video.get("r_frame_rate") if video else None,
        frames=frames,
        video_stream_present=video is not None,
    )
    size = format_raw.get("size")
    try:
        size_value = int(size) if size is not None else None
    except (TypeError, ValueError):
        size_value = None
    return MediaProbe(
        source_path=str(Path(source_path).resolve()),
        format_name=str(format_raw.get("format_name")) if format_raw.get("format_name") else None,
        duration_seconds=_safe_float(format_raw.get("duration")),
        size_bytes=size_value,
        streams=streams,
        video_stream=video,
        audio_streams=audio,
        frame_rate=frame_rate,
        raw=dict(payload),
    )


def probe_file(
    source: str | Path,
    *,
    ffprobe_path: str | None = None,
    inspect_frames: bool = True,
) -> MediaProbe:
    source_path = Path(source).resolve()
    if not source_path.is_file():
        raise MediaCommandError(f"Source media does not exist: {source_path}")
    ffprobe = ffprobe_path or find_tool("ffprobe")
    argv = (
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(source_path),
    )
    result = run_media_command(argv)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaCommandError(f"ffprobe returned invalid JSON for {source_path}: {exc}") from exc

    if inspect_frames:
        video = next(
            (
                item
                for item in payload.get("streams", [])
                if isinstance(item, dict) and item.get("codec_type") == "video"
            ),
            None,
        )
        if video is not None:
            duration = _safe_float(
                (payload.get("format") if isinstance(payload.get("format"), dict) else {}).get("duration")
            ) or 0.0
            sample_starts = [0.0]
            if duration > 8.0:
                sample_starts.extend((duration * 0.5, max(0.0, duration - 8.0)))
            frames: list[dict[str, Any]] = []
            seen_timestamps: set[str] = set()
            for window_index, start in enumerate(dict.fromkeys(round(value, 3) for value in sample_starts)):
                interval = "%+#240" if start == 0.0 else f"{start:.3f}%+#120"
                frame_result = run_media_command(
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
                        str(source_path),
                    ),
                    check=False,
                )
                if frame_result.returncode != 0:
                    continue
                try:
                    frame_payload = json.loads(frame_result.stdout)
                except json.JSONDecodeError:
                    continue
                for frame in frame_payload.get("frames", []) if isinstance(frame_payload, dict) else []:
                    if not isinstance(frame, dict):
                        continue
                    timestamp = frame.get("best_effort_timestamp_time")
                    if timestamp is None:
                        timestamp = frame.get("pkt_pts_time")
                    key = str(timestamp)
                    if timestamp is not None and key not in seen_timestamps:
                        seen_timestamps.add(key)
                        frame_with_window = dict(frame)
                        frame_with_window["_sermon_editor_sample_window"] = window_index
                        frames.append(frame_with_window)
            payload["frames"] = frames
    return probe_payload(payload, source_path)
