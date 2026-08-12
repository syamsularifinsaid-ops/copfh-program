"""Conservative protected-speech interval construction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from typing import Any

from ..analysis.asr import TranscriptWord
from ..utils.intervals import Interval, union_intervals


def word_interval(word: TranscriptWord | Mapping[str, Any]) -> Interval | None:
    try:
        if isinstance(word, Mapping):
            start, end = float(word["start"]), float(word["end"])
        else:
            start, end = float(word.start), float(word.end)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return (start, end) if math.isfinite(start) and math.isfinite(end) and 0 <= start < end else None


def guarded_word_intervals(
    words: Iterable[TranscriptWord | Mapping[str, Any]],
    *,
    guard_seconds: float = 0.10,
) -> list[Interval]:
    try:
        guard = float(guard_seconds)
    except (TypeError, ValueError, OverflowError):
        guard = 0.0
    if not math.isfinite(guard):
        guard = 0.0
    guard = max(0.0, guard)
    result: list[Interval] = []
    for word in words:
        interval = word_interval(word)
        if interval is None:
            continue
        result.append((max(0.0, interval[0] - guard), interval[1] + guard))
    return result


def build_protected_speech(
    vad_intervals: Iterable[Interval],
    words: Iterable[TranscriptWord | Mapping[str, Any]],
    *,
    guard_seconds: float = 0.10,
) -> list[Interval]:
    """Return VAD UNION guarded primary word intervals."""

    return union_intervals(
        [*vad_intervals, *guarded_word_intervals(words, guard_seconds=guard_seconds)]
    )
