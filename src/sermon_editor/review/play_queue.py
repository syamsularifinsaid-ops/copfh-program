"""Candidate-only fast-review queue."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Iterable, Mapping, Any


class ReviewMode(StrEnum):
    ALL = "ALL"
    CUT_CANDIDATES_ONLY = "CUT_CANDIDATES_ONLY"
    REVIEW_ONLY = "REVIEW_ONLY"
    KEPT_ONLY = "KEPT_ONLY"


@dataclass(frozen=True)
class ReviewItem:
    event_id: str
    play_start: float
    event_start: float
    event_end: float
    play_end: float
    decision: str
    user_state: str
    confidence: float
    reason_codes: tuple[str, ...]


def _effective_remove(event: Mapping[str, Any]) -> bool:
    state = str(event.get("event", event).get("user_state", "PENDING")) if isinstance(event.get("event", event), Mapping) else "PENDING"
    decision = str(event.get("decision", "KEEP"))
    refined_start = event.get("refined_start")
    refined_end = event.get("refined_end")
    if state == "REJECTED" or refined_start is None or refined_end is None:
        return False
    return state == "APPROVED" or decision == "AUTO_CUT"


def _event_value(event: Mapping[str, Any], key: str, default: Any = None) -> Any:
    nested = event.get("event")
    if isinstance(nested, Mapping) and key in nested:
        return nested[key]
    return event.get(key, default)


def build_play_queue(
    events: Iterable[Mapping[str, Any]],
    *,
    mode: ReviewMode = ReviewMode.REVIEW_ONLY,
    duration_seconds: float,
    context_before_seconds: float = 2.0,
    context_after_seconds: float = 2.0,
) -> list[ReviewItem]:
    items: list[ReviewItem] = []
    for event in events:
        decision = str(event.get("decision", "KEEP"))
        state = str(_event_value(event, "user_state", "PENDING"))
        effective = _effective_remove(event)
        if mode == ReviewMode.CUT_CANDIDATES_ONLY and not effective:
            continue
        if mode == ReviewMode.REVIEW_ONLY and (decision != "REVIEW" or state != "PENDING"):
            continue
        # Kept-only means the effective timeline will retain this event.  A
        # rejected AUTO_CUT or REVIEW candidate is therefore kept too; the
        # automatic decision alone must not hide it from a kept-range review.
        if mode == ReviewMode.KEPT_ONLY and effective:
            continue
        raw_start = float(event.get("refined_start") if event.get("refined_start") is not None else _event_value(event, "raw_start", 0.0))
        raw_end = float(event.get("refined_end") if event.get("refined_end") is not None else _event_value(event, "raw_end", raw_start))
        if raw_end <= raw_start:
            continue
        items.append(
            ReviewItem(
                event_id=str(_event_value(event, "id", "")),
                play_start=max(0.0, raw_start - max(0.0, context_before_seconds)),
                event_start=raw_start,
                event_end=raw_end,
                play_end=min(duration_seconds, raw_end + max(0.0, context_after_seconds)),
                decision=decision,
                user_state=state,
                confidence=float(_event_value(event, "confidence", 0.0)),
                reason_codes=tuple(str(code) for code in event.get("reason_codes", [])),
            )
        )
    return sorted(items, key=lambda item: (item.event_start, item.event_id))
