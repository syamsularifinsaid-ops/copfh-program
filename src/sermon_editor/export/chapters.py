"""Editable YouTube chapter candidate generation and export."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from ..analysis.asr import Transcript
from ..project.timeline import TimestampMap
from ..utils.paths import atomic_write_text


@dataclass(frozen=True)
class ChapterCandidate:
    source_seconds: float
    edited_seconds: float
    title: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_chapters(
    chapters: tuple[ChapterCandidate, ...] | list[ChapterCandidate],
    *,
    source_duration: float,
    edited_duration: float,
) -> tuple[ChapterCandidate, ...]:
    """Validate user-edited chapter coordinates before writing export files."""

    source_limit = float(source_duration)
    edited_limit = float(edited_duration)
    if not math.isfinite(source_limit) or not math.isfinite(edited_limit):
        raise ValueError("Chapter duration limits must be finite.")
    if source_limit <= 0 or edited_limit < 0:
        raise ValueError("Chapter duration limits are invalid.")
    result = tuple(chapters)
    previous_edited = -1.0
    for index, chapter in enumerate(result, start=1):
        source = float(chapter.source_seconds)
        edited = float(chapter.edited_seconds)
        title = " ".join(str(chapter.title).split())
        if not math.isfinite(source) or not math.isfinite(edited):
            raise ValueError(f"Chapter {index} contains a non-finite timestamp.")
        if source < 0 or source > source_limit:
            raise ValueError(f"Chapter {index} source timestamp is outside the source duration.")
        if edited < 0 or edited > edited_limit:
            raise ValueError(f"Chapter {index} edited timestamp is outside the edited duration.")
        if not title:
            raise ValueError(f"Chapter {index} title cannot be empty.")
        if edited < previous_edited:
            raise ValueError("Chapter timestamps must be sorted on the edited timeline.")
        previous_edited = edited
    return result


def generate_chapters(
    transcript: Transcript,
    timestamp_map: TimestampMap,
    *,
    minimum_spacing_seconds: float = 30.0,
    max_title_chars: int = 60,
) -> tuple[ChapterCandidate, ...]:
    spacing = float(minimum_spacing_seconds)
    if not math.isfinite(spacing) or spacing < 0:
        raise ValueError("minimum_spacing_seconds must be finite and non-negative.")
    if max_title_chars < 1:
        raise ValueError("max_title_chars must be positive.")
    candidates: list[ChapterCandidate] = []
    last_edited = -spacing
    for segment in transcript.segments:
        edited = timestamp_map.source_to_edited(segment.start)
        if edited is None:
            edited = timestamp_map.next_kept_edited(segment.start)
        if edited is None or edited >= timestamp_map.edited_duration or edited - last_edited < spacing:
            continue
        title = " ".join(segment.text.strip().split())[:max_title_chars] or "Chapter"
        source = timestamp_map.edited_to_source(edited)
        candidates.append(ChapterCandidate(source if source is not None else segment.start, edited, title))
        last_edited = edited
    if not candidates or candidates[0].edited_seconds > 0.01:
        first_source = timestamp_map.edited_to_source(0.0)
        candidates.insert(0, ChapterCandidate(first_source or 0.0, 0.0, "Introduction"))
    return tuple(candidates)


def _chapter_timestamp(seconds: float) -> str:
    total = max(0, round(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def serialize_chapters_txt(chapters: tuple[ChapterCandidate, ...]) -> str:
    return "\n".join(f"{_chapter_timestamp(item.edited_seconds)} {item.title}" for item in chapters) + "\n"


def serialize_chapters_csv(chapters: tuple[ChapterCandidate, ...]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("source_seconds", "edited_seconds", "timestamp", "title"))
    for item in chapters:
        writer.writerow((item.source_seconds, item.edited_seconds, _chapter_timestamp(item.edited_seconds), item.title))
    return output.getvalue()


def write_chapters(directory: str | Path, chapters: tuple[ChapterCandidate, ...]) -> dict[str, str]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "txt": target / "chapters.txt",
        "csv": target / "chapters.csv",
        "json": target / "chapters.json",
    }
    atomic_write_text(paths["txt"], serialize_chapters_txt(chapters))
    atomic_write_text(paths["csv"], serialize_chapters_csv(chapters))
    atomic_write_text(paths["json"], json.dumps([item.to_dict() for item in chapters], ensure_ascii=False, indent=2) + "\n")
    return {key: str(value) for key, value in paths.items()}
