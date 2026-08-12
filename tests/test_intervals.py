from __future__ import annotations

from sermon_editor.utils.intervals import valid_interval


def test_invalid_interval_values_are_rejected_without_raising() -> None:
    assert valid_interval(("not-a-time", 1.0)) is False
    assert valid_interval((0.0, "not-a-time")) is False
    assert valid_interval((0.0, float("nan"))) is False
