"""False-start/retake proposal detection; review-only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .asr import TranscriptSegment
from .fillers import text_similarity


@dataclass(frozen=True)
class RetakeCandidate:
    type: str
    raw_start: float
    raw_end: float
    confidence: float
    text: str
    detector: str = "transcript-retake"
    model_version: str = "rule-v1"


def detect_false_starts_and_retakes(
    segments: Iterable[TranscriptSegment],
    *,
    max_gap_seconds: float = 2.0,
    similarity_threshold: float = 0.72,
) -> tuple[RetakeCandidate, ...]:
    values = list(segments)
    results = []
    for previous, current in zip(values, values[1:]):
        gap = current.start - previous.end
        if gap < 0 or gap > max_gap_seconds:
            continue
        similarity = text_similarity(previous.text, current.text)
        if similarity >= similarity_threshold and len(previous.text.strip()) >= 2:
            previous_tokens = [token for token in previous.text.split() if token.strip()]
            previous_normalized = previous.text.strip()
            current_normalized = current.text.strip()
            # A very short, single-token fragment followed by a longer
            # similar phrase is a false start. Longer or similarly sized
            # segments remain the broader retake proposal. Both types are
            # review-only; this label only improves auditability and UI
            # filtering.
            candidate_type = (
                "false_start"
                if len(previous_tokens) == 1
                and len(previous_normalized) <= 4
                and len(current_normalized) > len(previous_normalized)
                else "retake"
            )
            results.append(
                RetakeCandidate(
                    candidate_type,
                    previous.start,
                    current.start,
                    min(0.95, similarity),
                    previous.text.strip(),
                )
            )
    return tuple(results)
