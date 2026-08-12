"""Speech-safe automatic decision policy."""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from typing import Iterable, Sequence

from ..analysis.sed import SoundEvent
from ..analysis.waveform import BoundaryRefinement, WaveformFeatures, refine_boundaries
from ..utils.intervals import Interval, overlap_seconds, union_intervals, valid_interval


class EventType(StrEnum):
    COUGH = "cough"
    THROAT_CLEAR = "throat_clear"
    LONG_SILENCE = "long_silence"
    FILLER = "filler"
    CUSTOM_PHRASE = "custom_phrase"
    REPEAT = "repeat"
    FALSE_START = "false_start"
    RETAKE = "retake"


class AutomaticDecision(StrEnum):
    AUTO_CUT = "AUTO_CUT"
    REVIEW = "REVIEW"
    KEEP = "KEEP"


class UserState(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class CandidateEvent:
    id: str
    type: str
    raw_start: float
    raw_end: float
    confidence: float
    detector: str
    model_version: str
    user_state: UserState = UserState.PENDING
    metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        event_type: str,
        raw_start: float,
        raw_end: float,
        confidence: float,
        *,
        detector: str,
        model_version: str,
        event_id: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> "CandidateEvent":
        stable_id = uuid.uuid5(
            uuid.NAMESPACE_URL,
            "sermon-editor:event:" + "|".join(
                (
                    str(event_type),
                    f"{float(raw_start):.6f}",
                    f"{float(raw_end):.6f}",
                    str(detector),
                    str(model_version),
                )
            ),
        )
        return cls(
            id=event_id or str(stable_id),
            type=str(event_type),
            raw_start=float(raw_start),
            raw_end=float(raw_end),
            confidence=float(confidence),
            detector=detector,
            model_version=model_version,
            metadata=metadata or {},
        )

    @classmethod
    def from_sound_event(cls, event: SoundEvent, *, event_id: str | None = None) -> "CandidateEvent":
        return cls.create(
            event.type,
            event.raw_start,
            event.raw_end,
            event.confidence,
            detector=event.detector,
            model_version=event.model_version,
            event_id=event_id,
            metadata={"mean_score": event.mean_score, "frame_count": event.frame_count},
        )

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["user_state"] = self.user_state.value
        return value

    def with_user_state(self, user_state: UserState) -> "CandidateEvent":
        return replace(self, user_state=user_state)


@dataclass(frozen=True)
class DecisionResult:
    event: CandidateEvent
    decision: AutomaticDecision
    refined_start: float | None
    refined_end: float | None
    proposed_start: float | None
    proposed_end: float | None
    raw_speech_overlap_seconds: float
    refined_speech_overlap_seconds: float
    refinement_status: str
    refinement_confidence: float
    reason_codes: tuple[str, ...]
    boundary: BoundaryRefinement | None = None

    @property
    def user_state(self) -> UserState:
        return self.event.user_state

    @property
    def effective_remove(self) -> bool:
        if self.event.user_state == UserState.REJECTED:
            return False
        if self.refined_start is None or self.refined_end is None:
            return False
        if self.event.user_state == UserState.APPROVED:
            return True
        return self.decision == AutomaticDecision.AUTO_CUT

    @property
    def effective_interval(self) -> Interval | None:
        if not self.effective_remove or self.refined_start is None or self.refined_end is None:
            return None
        return self.refined_start, self.refined_end

    @property
    def raw_speech_overlap_ratio(self) -> float:
        duration = max(0.0, self.event.raw_end - self.event.raw_start)
        return self.raw_speech_overlap_seconds / duration if duration else 0.0

    @property
    def refined_speech_overlap_ratio(self) -> float:
        if self.refined_start is None or self.refined_end is None:
            return 0.0
        duration = max(0.0, self.refined_end - self.refined_start)
        return self.refined_speech_overlap_seconds / duration if duration else 0.0

    def with_user_state(self, user_state: UserState) -> "DecisionResult":
        reason_codes = [
            code for code in self.reason_codes if code not in {"USER_APPROVED", "USER_REJECTED"}
        ]
        if user_state == UserState.APPROVED:
            reason_codes.append("USER_APPROVED")
        elif user_state == UserState.REJECTED:
            reason_codes.append("USER_REJECTED")
        return replace(
            self,
            event=self.event.with_user_state(user_state),
            reason_codes=tuple(dict.fromkeys(reason_codes)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "event": self.event.to_dict(),
            "decision": self.decision.value,
            "refined_start": self.refined_start,
            "refined_end": self.refined_end,
            "proposed_start": self.proposed_start,
            "proposed_end": self.proposed_end,
            "raw_speech_overlap_seconds": self.raw_speech_overlap_seconds,
            "raw_speech_overlap_ratio": self.raw_speech_overlap_ratio,
            "refined_speech_overlap_seconds": self.refined_speech_overlap_seconds,
            "refined_speech_overlap_ratio": self.refined_speech_overlap_ratio,
            "refinement_status": self.refinement_status,
            "refinement_confidence": self.refinement_confidence,
            "reason_codes": list(self.reason_codes),
            "boundary_refinement": asdict(self.boundary) if self.boundary is not None else None,
            "effective_remove": self.effective_remove,
        }


@dataclass(frozen=True)
class DecisionPolicy:
    # Discovery threshold is intentionally below the AUTO_CUT confidence gate;
    # medium-confidence events stay REVIEW-only.
    candidate_threshold: float = 0.20
    high_confidence_threshold: float = 0.85
    max_auto_cut_seconds: float = 2.50
    pre_padding_seconds: float = 0.08
    post_padding_seconds: float = 0.12
    search_radius_seconds: float = 0.25
    auto_cut_types: tuple[str, ...] = (EventType.COUGH.value, EventType.THROAT_CLEAR.value)
    boundary_quiet_energy_threshold: float = 0.04


class DecisionEngine:
    def __init__(self, policy: DecisionPolicy | None = None):
        self.policy = policy or DecisionPolicy()

    def evaluate(
        self,
        event: CandidateEvent,
        *,
        waveform: WaveformFeatures,
        protected_speech: Iterable[Sequence[float]],
    ) -> DecisionResult:
        protected = union_intervals(
            tuple(map(float, item))
            for item in protected_speech
            if valid_interval(item)
        )
        # The safety policy is intentionally stricter than a caller-supplied
        # list: transcript/silence candidates can never become automatic cuts.
        safe_auto_cut_types = {
            EventType.COUGH.value,
            EventType.THROAT_CLEAR.value,
        }
        is_auto_cut_type = event.type in self.policy.auto_cut_types and event.type in safe_auto_cut_types
        reasons: list[str] = []
        raw_overlap = sum(overlap_seconds((event.raw_start, event.raw_end), item) for item in protected)
        boundary: BoundaryRefinement | None = None
        if not valid_interval((event.raw_start, event.raw_end)) or not (
            math.isfinite(event.confidence) and math.isfinite(event.raw_start) and math.isfinite(event.raw_end)
        ):
            return self._result(
                event,
                AutomaticDecision.KEEP,
                None,
                raw_overlap,
                0.0,
                "INVALID_RANGE",
                ("INVALID_RANGE",),
            )
        if event.confidence < self.policy.candidate_threshold:
            reasons.append("LOW_EVENT_SCORE")
            return self._result(event, AutomaticDecision.KEEP, None, raw_overlap, 0.0, "NOT_RUN", reasons)
        if event.confidence < self.policy.high_confidence_threshold:
            reasons.append("MEDIUM_EVENT_SCORE")
        else:
            reasons.append("HIGH_EVENT_SCORE")
        if raw_overlap > 0:
            reasons.append("RAW_SPEECH_OVERLAP")
        if event.type not in self.policy.auto_cut_types:
            reasons.append("REVIEW_ONLY_EVENT_TYPE")
        boundary = refine_boundaries(
            waveform,
            event.raw_start,
            event.raw_end,
            protected_intervals=protected,
            search_radius_seconds=self.policy.search_radius_seconds,
            pre_padding_seconds=self.policy.pre_padding_seconds,
            post_padding_seconds=self.policy.post_padding_seconds,
            quiet_energy_threshold=self.policy.boundary_quiet_energy_threshold,
            # Any candidate that overlaps protected speech remains REVIEW and
            # can never become AUTO_CUT.  Still retain a waveform boundary so
            # an explicit human approval is a real, auditable override rather
            # than a state change that cannot be rendered.
            allow_protected_overlap=raw_overlap > 0,
            require_quiet=is_auto_cut_type,
        )
        refined_overlap = boundary.protected_overlap_seconds
        if boundary.status == "PASS":
            reasons.append("WAVEFORM_BOUNDARY_SNAPPED")
            if refined_overlap == 0:
                reasons.append("NO_SPEECH_OVERLAP")
        elif boundary.status == "RAW_SPEECH_OVERLAP":
            reasons.append("RAW_SPEECH_OVERLAP")
        elif boundary.status == "REFINED_SPEECH_OVERLAP":
            reasons.append("REFINED_SPEECH_OVERLAP")
        else:
            reasons.append("WAVEFORM_REFINEMENT_FAILED")
        if boundary.interval:
            refined_duration = boundary.interval[1] - boundary.interval[0]
            if refined_duration > self.policy.max_auto_cut_seconds:
                reasons.append("EVENT_TOO_LONG")
        if boundary.padding_shrunk:
            reasons.append("PADDING_SHRUNK_FOR_SPEECH")

        if raw_overlap > 0 or not is_auto_cut_type:
            decision = AutomaticDecision.REVIEW
        elif boundary.status != "PASS":
            decision = AutomaticDecision.REVIEW
        elif refined_overlap > 0:
            decision = AutomaticDecision.REVIEW
        elif event.confidence < self.policy.high_confidence_threshold:
            decision = AutomaticDecision.REVIEW
        elif boundary.interval and boundary.interval[1] - boundary.interval[0] > self.policy.max_auto_cut_seconds:
            decision = AutomaticDecision.REVIEW
        else:
            decision = AutomaticDecision.AUTO_CUT
        return DecisionResult(
            event=event,
            decision=decision,
            refined_start=boundary.refined_start,
            refined_end=boundary.refined_end,
            proposed_start=boundary.proposed_start,
            proposed_end=boundary.proposed_end,
            raw_speech_overlap_seconds=raw_overlap,
            refined_speech_overlap_seconds=refined_overlap,
            refinement_status=boundary.status,
            refinement_confidence=boundary.confidence,
            reason_codes=tuple(dict.fromkeys(reasons)),
            boundary=boundary,
        )

    @staticmethod
    def _result(
        event: CandidateEvent,
        decision: AutomaticDecision,
        boundary: BoundaryRefinement | None,
        raw_overlap: float,
        refined_overlap: float,
        status: str,
        reasons: Sequence[str],
    ) -> DecisionResult:
        return DecisionResult(
            event=event,
            decision=decision,
            refined_start=boundary.refined_start if boundary else None,
            refined_end=boundary.refined_end if boundary else None,
            proposed_start=boundary.proposed_start if boundary else None,
            proposed_end=boundary.proposed_end if boundary else None,
            raw_speech_overlap_seconds=raw_overlap,
            refined_speech_overlap_seconds=refined_overlap,
            refinement_status=status,
            refinement_confidence=boundary.confidence if boundary else 0.0,
            reason_codes=tuple(dict.fromkeys(reasons)),
            boundary=boundary,
        )
