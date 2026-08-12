"""Sequential, resumable batch analysis queue."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from threading import Event
from typing import Callable, Iterable

from ..utils.paths import atomic_write_text


SUPPORTED_MEDIA_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v"}


class BatchState(StrEnum):
    PENDING = "pending"
    PROBING = "probing"
    ANALYZING = "analyzing"
    REVIEW_READY = "review_ready"
    FAILED = "failed"
    CANCELED = "canceled"
    RENDERED = "rendered"


@dataclass
class BatchJob:
    source: str
    state: BatchState = BatchState.PENDING
    error: str | None = None
    project: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "state": self.state.value,
            "error": self.error,
            "project": self.project,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "BatchJob":
        return cls(
            source=str(value.get("source", "")),
            state=BatchState(str(value.get("state", BatchState.PENDING.value))),
            error=str(value["error"]) if value.get("error") else None,
            project=str(value["project"]) if value.get("project") else None,
        )


def scan_media_files(directory: str | Path) -> tuple[Path, ...]:
    root = Path(directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if root.name.lower().endswith(".sermonedit"):
        return ()
    media: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_MEDIA_EXTENSIONS:
            continue
        relative_parts = path.relative_to(root).parts[:-1]
        if any(part.lower().endswith(".sermonedit") for part in relative_parts):
            continue
        media.append(path)
    return tuple(sorted(media))


@dataclass
class BatchRunner:
    analyze_one: Callable[[Path], str]
    continue_on_error: bool = True
    jobs: list[BatchJob] = field(default_factory=list)
    cancel_event: Event = field(default_factory=Event)
    state_path: str | Path | None = None
    resume: bool = False
    progress_callback: Callable[[BatchJob], None] | None = None

    def __post_init__(self) -> None:
        if not self.resume or self.state_path is None:
            return
        path = Path(self.state_path)
        if not path.is_file():
            return
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            raw_jobs = value.get("jobs", []) if isinstance(value, dict) else []
            if isinstance(raw_jobs, list):
                self.jobs = [BatchJob.from_dict(item) for item in raw_jobs if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # A corrupt progress file must not turn a user-selected resume into
            # an unsafe media operation; start a fresh in-memory queue instead.
            self.jobs = []

    def add_sources(self, sources: Iterable[str | Path]) -> None:
        existing = {job.source for job in self.jobs}
        for source in sources:
            resolved = str(Path(source).resolve())
            if resolved not in existing:
                self.jobs.append(BatchJob(resolved))
                existing.add(resolved)
        self._persist()

    def cancel(self) -> None:
        self.cancel_event.set()
        self._notify()
        self._persist()

    def run(self) -> tuple[BatchJob, ...]:
        for job in self.jobs:
            if self.resume and job.state == BatchState.REVIEW_READY:
                continue
            if self.resume and job.state == BatchState.CANCELED:
                job.state = BatchState.PENDING
            if self.cancel_event.is_set():
                job.state = BatchState.CANCELED
                self._notify(job)
                self._persist()
                continue
            try:
                job.state = BatchState.PROBING
                self._notify(job)
                self._persist()
                job.state = BatchState.ANALYZING
                self._notify(job)
                self._persist()
                job.project = self.analyze_one(Path(job.source))
                job.state = BatchState.CANCELED if self.cancel_event.is_set() else BatchState.REVIEW_READY
            except Exception as exc:
                if self.cancel_event.is_set():
                    job.state = BatchState.CANCELED
                    job.error = f"Canceled: {type(exc).__name__}: {exc}"
                else:
                    job.state = BatchState.FAILED
                    job.error = f"{type(exc).__name__}: {exc}"
                self._notify(job)
                self._persist()
                if not self.continue_on_error:
                    break
            self._notify(job)
            self._persist()
        return tuple(self.jobs)

    def _persist(self) -> None:
        if self.state_path is None:
            return
        path = Path(self.state_path)
        atomic_write_text(
            path,
            json.dumps(
                {
                    "format_version": 1,
                    "jobs": [job.to_dict() for job in self.jobs],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )

    def _notify(self, job: BatchJob | None = None) -> None:
        if self.progress_callback is not None:
            self.progress_callback(job or (self.jobs[-1] if self.jobs else BatchJob("", BatchState.PENDING)))
