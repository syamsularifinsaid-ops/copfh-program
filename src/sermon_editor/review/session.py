"""Persistent review decisions for a project timeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..project.store import ProjectStore
from ..utils.intervals import valid_interval
from ..utils.paths import atomic_write_text
from .play_queue import ReviewMode, ReviewItem, build_play_queue


@dataclass
class ReviewSession:
    store: ProjectStore
    timeline: dict[str, Any]

    @classmethod
    def load(cls, store: ProjectStore) -> "ReviewSession":
        store.verify_source(strict=True)
        path = store.analysis_dir / "timeline.json"
        if not path.is_file():
            raise FileNotFoundError(f"Timeline is not available: {path}")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Timeline JSON root must be an object.")
        session = cls(store, value)
        previous_effective = [
            event.get("effective_remove")
            for event in session.events
        ]
        previous_cuts = value.get("automatic_cuts")
        session._recalculate_effective_cuts()
        if previous_effective != [event.get("effective_remove") for event in session.events] or previous_cuts != value.get("automatic_cuts"):
            session.save()
        return session

    @property
    def events(self) -> list[dict[str, Any]]:
        return [event for event in self.timeline.get("events", []) if isinstance(event, dict)]

    def queue(
        self,
        mode: ReviewMode,
        *,
        context_before_seconds: float = 2.0,
        context_after_seconds: float = 2.0,
    ) -> list[ReviewItem]:
        raw_probe = self.store.payload().get("probe")
        probe = raw_probe if isinstance(raw_probe, dict) else {}
        duration = float(probe.get("duration_seconds") or 0.0)
        if duration <= 0:
            duration = max(
                (float(event.get("refined_end") or event.get("event", {}).get("raw_end", 0.0)) for event in self.events),
                default=0.0,
            )
        return build_play_queue(
            self.events,
            mode=mode,
            duration_seconds=duration,
            context_before_seconds=context_before_seconds,
            context_after_seconds=context_after_seconds,
        )

    def set_user_state(self, event_id: str, state: str) -> None:
        if state not in {"PENDING", "APPROVED", "REJECTED"}:
            raise ValueError(f"Invalid user state: {state}")
        matched: dict[str, Any] | None = None
        for event in self.events:
            nested = event.get("event") if isinstance(event.get("event"), dict) else None
            if nested and str(nested.get("id")) == event_id:
                nested["user_state"] = state
                matched = event
                break
            if str(event.get("id")) == event_id:
                event["user_state"] = state
                matched = event
                break
        else:
            raise KeyError(f"Unknown event id: {event_id}")
        self._record_user_reason(matched, state)
        self._recalculate_effective_cuts()
        self.save()

    def approve(self, event_id: str) -> None:
        self.set_user_state(event_id, "APPROVED")

    def reject(self, event_id: str) -> None:
        self.set_user_state(event_id, "REJECTED")

    def reset(self, event_id: str) -> None:
        self.set_user_state(event_id, "PENDING")

    def approve_all_safe(self) -> int:
        changed = 0
        for event in self.events:
            if event.get("decision") == "AUTO_CUT":
                nested = event.get("event") if isinstance(event.get("event"), dict) else event
                # A bulk approval may promote only untouched automatic
                # decisions.  An explicit user rejection is authoritative and
                # must not be silently reversed by a later convenience action.
                if nested.get("user_state", "PENDING") == "PENDING":
                    nested["user_state"] = "APPROVED"
                    self._record_user_reason(event, "APPROVED")
                    changed += 1
        self._recalculate_effective_cuts()
        self.save()
        return changed

    @staticmethod
    def _record_user_reason(event: dict[str, Any] | None, state: str) -> None:
        """Persist the human override as an auditable reason code."""

        if event is None:
            return
        codes = [str(code) for code in event.get("reason_codes", [])]
        codes = [code for code in codes if code not in {"USER_APPROVED", "USER_REJECTED"}]
        if state == "APPROVED":
            codes.append("USER_APPROVED")
        elif state == "REJECTED":
            codes.append("USER_REJECTED")
        event["reason_codes"] = list(dict.fromkeys(codes))

    def _recalculate_effective_cuts(self) -> None:
        cuts: list[list[float]] = []
        for event in self.events:
            nested = event.get("event") if isinstance(event.get("event"), dict) else event
            state = str(nested.get("user_state", "PENDING"))
            decision = str(event.get("decision", "KEEP"))
            start, end = event.get("refined_start"), event.get("refined_end")
            effective = (
                state in {"PENDING", "APPROVED"}
                and start is not None
                and end is not None
                and valid_interval((start, end))
                and (state == "APPROVED" or decision == "AUTO_CUT")
            )
            event["effective_remove"] = effective
            if effective:
                cuts.append([float(start), float(end)])
        self.timeline["automatic_cuts"] = cuts

    def save(self) -> None:
        path = self.store.analysis_dir / "timeline.json"
        atomic_write_text(path, json.dumps(self.timeline, ensure_ascii=False, indent=2) + "\n")
        self.store.record_stage("review", {"path": str(path), "events": len(self.events)})
