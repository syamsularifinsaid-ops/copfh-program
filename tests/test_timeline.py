from __future__ import annotations

import pytest

from sermon_editor.project.timeline import TimelineError, TimestampMap, build_keep_ranges


def test_keep_ranges_and_timestamp_map() -> None:
    keep = build_keep_ranges(10.0, [(2.0, 3.0), (5.0, 6.0)])
    assert keep == [(0.0, 2.0), (3.0, 5.0), (6.0, 10.0)]
    mapping = TimestampMap.from_keep_ranges(10.0, keep)
    assert mapping.edited_duration == pytest.approx(8.0)
    assert mapping.source_to_edited(3.5) == pytest.approx(2.5)
    assert mapping.source_to_edited(2.5) is None
    assert mapping.edited_to_source(2.5) == pytest.approx(3.5)
    assert mapping.map_interval(1.5, 3.5) == [(1.5, 2.0), (2.0, 2.5)]


def test_timestamp_map_rejects_overlapping_keep_ranges() -> None:
    with pytest.raises(TimelineError, match="overlap"):
        TimestampMap.from_keep_ranges(10.0, [(0.0, 4.0), (3.0, 10.0)])


def test_keep_ranges_reject_nonfinite_duration() -> None:
    with pytest.raises(TimelineError, match="positive"):
        build_keep_ranges(float("nan"), [])
