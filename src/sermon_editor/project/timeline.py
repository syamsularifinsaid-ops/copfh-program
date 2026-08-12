"""Non-destructive source-to-edited timeline mapping."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from ..utils.intervals import Interval, union_intervals, valid_interval


class TimelineError(ValueError):
    """Raised when source timeline ranges are invalid."""


@dataclass(frozen=True)
class TimelineClip:
    source_start: float
    source_end: float
    edited_start: float
    edited_end: float


def build_keep_ranges(
    duration_seconds: float,
    removals: Iterable[Sequence[float]],
) -> list[Interval]:
    try:
        duration_seconds = float(duration_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TimelineError("Timeline duration must be a finite positive number.") from exc
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise TimelineError("Timeline duration must be positive.")
    normalized = union_intervals(
        [
            (max(0.0, float(start)), min(duration_seconds, float(end)))
            for start, end in removals
            if valid_interval((float(start), float(end)))
            and float(start) < duration_seconds
            and float(end) > 0
        ]
    )
    keep: list[Interval] = []
    cursor = 0.0
    for start, end in normalized:
        if start > cursor:
            keep.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration_seconds:
        keep.append((cursor, duration_seconds))
    return [(start, end) for start, end in keep if end - start > 1e-6]


@dataclass(frozen=True)
class TimestampMap:
    clips: tuple[TimelineClip, ...]
    source_duration: float
    edited_duration: float

    @classmethod
    def from_keep_ranges(cls, source_duration: float, keep_ranges: Iterable[Sequence[float]]) -> "TimestampMap":
        source_duration = float(source_duration)
        if not math.isfinite(source_duration) or source_duration <= 0:
            raise TimelineError("Source duration must be positive.")
        clips: list[TimelineClip] = []
        edited_cursor = 0.0
        for raw_start, raw_end in keep_ranges:
            start, end = float(raw_start), float(raw_end)
            if not valid_interval((start, end)) or start < -1e-6 or end > source_duration + 1e-6:
                raise TimelineError(f"Invalid KEEP range: {(start, end)}")
            start = max(0.0, start)
            end = min(source_duration, end)
            if clips and start < clips[-1].source_end - 1e-9:
                raise TimelineError(f"KEEP ranges overlap or are out of order: {(start, end)}")
            duration = end - start
            if duration <= 0:
                raise TimelineError(f"KEEP range is empty: {(start, end)}")
            clips.append(TimelineClip(start, end, edited_cursor, edited_cursor + duration))
            edited_cursor += duration
        return cls(tuple(clips), source_duration, edited_cursor)

    def source_to_edited(self, seconds: float, *, boundary: str = "none") -> float | None:
        value = float(seconds)
        for clip in self.clips:
            if clip.source_start <= value < clip.source_end:
                return clip.edited_start + (value - clip.source_start)
            if boundary == "start" and value == clip.source_end:
                return clip.edited_end
            if boundary == "end" and value == clip.source_start:
                return clip.edited_start
        if value == self.source_duration and self.clips:
            return self.edited_duration
        return None

    def edited_to_source(self, seconds: float) -> float | None:
        value = float(seconds)
        for clip in self.clips:
            if clip.edited_start <= value < clip.edited_end:
                return clip.source_start + (value - clip.edited_start)
        if value == self.edited_duration and self.clips:
            return self.clips[-1].source_end
        return None

    def next_kept_edited(self, seconds: float) -> float | None:
        """Map a source time to the next valid KEEP position.

        This is intentionally separate from ``source_to_edited``: chapter
        generation must not place a chapter inside a removed interval, but a
        regular subtitle lookup should continue to return ``None`` for content
        that was actually removed.
        """

        value = float(seconds)
        if not self.clips:
            return None
        for clip in self.clips:
            if value <= clip.source_start:
                return clip.edited_start
            if clip.source_start <= value < clip.source_end:
                return clip.edited_start + (value - clip.source_start)
        return self.edited_duration

    def map_interval(self, start: float, end: float) -> list[Interval]:
        """Map only kept pieces of a source interval to edited time."""

        mapped: list[Interval] = []
        for clip in self.clips:
            overlap_start = max(float(start), clip.source_start)
            overlap_end = min(float(end), clip.source_end)
            if overlap_end <= overlap_start:
                continue
            mapped.append(
                (
                    clip.edited_start + (overlap_start - clip.source_start),
                    clip.edited_start + (overlap_end - clip.source_start),
                )
            )
        return mapped

    def to_dict(self) -> dict[str, object]:
        return {
            "source_duration": self.source_duration,
            "edited_duration": self.edited_duration,
            "clips": [
                {
                    "source_start": clip.source_start,
                    "source_end": clip.source_end,
                    "edited_start": clip.edited_start,
                    "edited_end": clip.edited_end,
                }
                for clip in self.clips
            ],
        }
