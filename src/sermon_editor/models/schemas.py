"""Small shared value schemas for the non-destructive project boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Decision(StrEnum):
    AUTO_CUT = "AUTO_CUT"
    REVIEW = "REVIEW"
    KEEP = "KEEP"


class UserState(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class SourceReference:
    """Stable source identity recorded before any analysis or render stage."""

    path: str
    sha256: str | None = None
    size_bytes: int | None = None
