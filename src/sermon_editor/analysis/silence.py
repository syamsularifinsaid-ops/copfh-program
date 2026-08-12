"""Long-silence candidate generation; review-only by policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..utils.intervals import Interval, overlap_seconds


@dataclass(frozen=True)
class SilenceCandidate:
    raw_start: float
    raw_end: float
    confidence: float
    detector: str = "waveform+vad"
    model_version: str = "rule-v1"

    @property
    def type(self) -> str:
        return "long_silence"


def detect_long_silences(
    low_energy: Iterable[Interval],
    speech_intervals: Iterable[Interval],
    *,
    minimum_seconds: float = 2.5,
    preserve_before_seconds: float = 0.0,
    preserve_after_seconds: float = 0.0,
) -> tuple[SilenceCandidate, ...]:
    """Keep only low-energy regions with no VAD speech overlap."""

    speech = list(speech_intervals)
    results = []
    for start, end in low_energy:
        safe_start = start + max(0.0, preserve_before_seconds)
        safe_end = end - max(0.0, preserve_after_seconds)
        if safe_end - safe_start < minimum_seconds:
            continue
        if any(overlap_seconds((safe_start, safe_end), interval) > 0 for interval in speech):
            continue
        results.append(SilenceCandidate(safe_start, safe_end, 0.80))
    return tuple(results)
