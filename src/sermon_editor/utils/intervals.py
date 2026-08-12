"""Deterministic interval operations used by safety gates and timeline code."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Interval = tuple[float, float]


def valid_interval(value: Sequence[float]) -> bool:
    try:
        if len(value) != 2:
            return False
        start, end = float(value[0]), float(value[1])
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(start) and math.isfinite(end) and 0 <= start < end


def overlap_seconds(left: Sequence[float], right: Sequence[float]) -> float:
    start = max(float(left[0]), float(right[0]))
    end = min(float(left[1]), float(right[1]))
    return max(0.0, end - start)


def intersects(interval: Sequence[float], others: Iterable[Sequence[float]]) -> bool:
    return any(overlap_seconds(interval, other) > 0.0 for other in others)


def union_intervals(intervals: Iterable[Sequence[float]], *, merge_gap: float = 0.0) -> list[Interval]:
    values = sorted(
        (float(item[0]), float(item[1]))
        for item in intervals
        if len(item) == 2 and valid_interval(item)
    )
    if not values:
        return []
    merged: list[Interval] = [values[0]]
    for start, end in values[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end + merge_gap:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged
