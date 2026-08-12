"""Review playback-rate state."""

from __future__ import annotations

from dataclasses import dataclass


ALLOWED_PLAYBACK_RATES = (1.0, 1.5, 2.0, 3.0, 4.0)


@dataclass
class PlaybackRateState:
    rate: float = 1.5

    def __post_init__(self) -> None:
        self.set(self.rate)

    def set(self, value: float) -> float:
        value = float(value)
        if value not in ALLOWED_PLAYBACK_RATES:
            raise ValueError(f"Unsupported playback rate: {value}")
        self.rate = value
        return self.rate

