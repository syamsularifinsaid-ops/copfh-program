"""Transcript filler and repeated-token candidates; never auto-cut."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable

from .asr import TranscriptWord


@dataclass(frozen=True)
class TranscriptCandidate:
    type: str
    raw_start: float
    raw_end: float
    confidence: float
    text: str
    detector: str = "transcript-intelligence"
    model_version: str = "rule-v1"


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]+", "", text).lower()


def detect_fillers(
    words: Iterable[TranscriptWord],
    *,
    tokens: Iterable[str] = ("어", "음"),
    custom_phrases: Iterable[str] = (),
) -> tuple[TranscriptCandidate, ...]:
    values = list(words)
    normalized_tokens = {_normalize(token) for token in tokens if _normalize(token)}
    normalized_phrases = [
        tuple(_normalize(piece) for piece in phrase.split() if _normalize(piece))
        for phrase in custom_phrases
    ]
    normalized_phrases = [phrase for phrase in normalized_phrases if phrase]
    results = []
    for word in values:
        if _normalize(word.text) in normalized_tokens:
            results.append(
                TranscriptCandidate("filler", word.start, word.end, 0.75, word.text.strip())
            )
    for phrase in normalized_phrases:
        width = len(phrase)
        for start in range(0, len(values) - width + 1):
            window = tuple(_normalize(word.text) for word in values[start : start + width])
            if window == phrase:
                results.append(
                    TranscriptCandidate(
                        "custom_phrase",
                        values[start].start,
                        values[start + width - 1].end,
                        0.75,
                        " ".join(word.text.strip() for word in values[start : start + width]),
                    )
                )
    return tuple(results)


def detect_repeated_words(
    words: Iterable[TranscriptWord],
    *,
    max_gap_seconds: float = 0.8,
) -> tuple[TranscriptCandidate, ...]:
    values = list(words)
    results = []
    for previous, current in zip(values, values[1:]):
        left, right = _normalize(previous.text), _normalize(current.text)
        if left and left == right and current.start - previous.end <= max_gap_seconds:
            results.append(
                TranscriptCandidate("repeat", previous.start, current.end, 0.70, f"{previous.text}{current.text}")
            )
    return tuple(results)


def detect_repeated_phrases(
    words: Iterable[TranscriptWord],
    *,
    max_phrase_words: int = 3,
    max_gap_seconds: float = 0.8,
) -> tuple[TranscriptCandidate, ...]:
    """Find adjacent repeated short phrases as review-only proposals."""

    values = list(words)
    if max_phrase_words < 2:
        return ()
    results: dict[tuple[float, float], TranscriptCandidate] = {}
    for width in range(2, max_phrase_words + 1):
        for start in range(0, len(values) - 2 * width + 1):
            first = values[start : start + width]
            second = values[start + width : start + 2 * width]
            first_tokens = tuple(_normalize(word.text) for word in first)
            second_tokens = tuple(_normalize(word.text) for word in second)
            if not first_tokens or first_tokens != second_tokens or not all(first_tokens):
                continue
            if second[0].start - first[-1].end > max_gap_seconds:
                continue
            interval = (first[0].start, second[-1].end)
            results[interval] = TranscriptCandidate(
                "repeat",
                interval[0],
                interval[1],
                0.72,
                " ".join(word.text.strip() for word in (*first, *second)),
            )
    return tuple(sorted(results.values(), key=lambda item: (item.raw_start, item.raw_end)))


def text_similarity(left: str, right: str) -> float:
    left_normalized, right_normalized = _normalize(left), _normalize(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized in right_normalized or right_normalized in left_normalized:
        return 1.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()
