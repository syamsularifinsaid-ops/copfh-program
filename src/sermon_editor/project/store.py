"""Resumable, non-destructive `.sermonedit` project storage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import AppConfig, config_as_dict, config_from_dict, default_config
from ..media.probe import MediaProbe
from ..utils.paths import atomic_write_text, project_path_for_source, sha256_file


class ProjectError(RuntimeError):
    """Base error for project creation, loading, and source validation."""


class SourceChangedError(ProjectError):
    """Raised when a source no longer matches its recorded checksum."""


@dataclass(frozen=True)
class SourceVerification:
    path: str
    recorded_sha256: str
    current_sha256: str | None
    unchanged: bool
    exists: bool


PROJECT_FORMAT_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectStore:
    """Owns only project-side files and never mutates source media."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        self.project_file = self.directory / "project.json"
        self.config_file = self.directory / "config.json"
        self.analysis_dir = self.directory / "analysis"
        self.cache_dir = self.directory / "cache"
        self.logs_dir = self.directory / "logs"
        self.exports_dir = self.directory / "exports"

    @classmethod
    def for_source(cls, source: str | Path, suffix: str = ".sermonedit") -> "ProjectStore":
        return cls(project_path_for_source(source, suffix=suffix))

    @classmethod
    def create(
        cls,
        source: str | Path,
        *,
        probe: MediaProbe | None = None,
        config: AppConfig | None = None,
        directory: str | Path | None = None,
    ) -> "ProjectStore":
        source_path = Path(source).resolve()
        if not source_path.is_file():
            raise ProjectError(f"Source media does not exist: {source_path}")
        store = cls(directory or project_path_for_source(source_path))
        if store.project_file.is_file():
            existing = cls.load(store.directory)
            existing.verify_source(strict=True)
            if probe is not None and not existing.payload().get("probe"):
                existing.update_probe(probe)
            return existing
        store._make_dirs()
        now = _now()
        payload: dict[str, Any] = {
            "format_version": PROJECT_FORMAT_VERSION,
            "created_at": now,
            "updated_at": now,
            "source": {
                "path": str(source_path),
                "sha256": sha256_file(source_path),
                "size_bytes": source_path.stat().st_size,
            },
            "probe": probe.to_dict() if probe else None,
            "stages": {},
        }
        store._write_payload(payload, config or default_config())
        if probe is not None:
            atomic_write_text(
                store.analysis_dir / "probe.json",
                json.dumps(probe.to_dict(), ensure_ascii=False, indent=2) + "\n",
            )
        return store

    @classmethod
    def load(cls, directory: str | Path) -> "ProjectStore":
        store = cls(directory)
        if not store.project_file.is_file():
            raise ProjectError(f"Project file does not exist: {store.project_file}")
        try:
            payload = json.loads(store.project_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(f"Could not load project: {store.project_file}: {exc}") from exc
        if payload.get("format_version") != PROJECT_FORMAT_VERSION:
            raise ProjectError(
                f"Unsupported project format: {payload.get('format_version')} (expected {PROJECT_FORMAT_VERSION})"
            )
        return store

    def _make_dirs(self) -> None:
        for path in (self.directory, self.analysis_dir, self.cache_dir, self.logs_dir, self.exports_dir):
            path.mkdir(parents=True, exist_ok=True)

    def _read_payload(self) -> dict[str, Any]:
        try:
            value = json.loads(self.project_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(f"Could not read project: {self.project_file}: {exc}") from exc
        if not isinstance(value, dict):
            raise ProjectError("Project JSON root must be an object.")
        return value

    def _write_payload(self, payload: dict[str, Any], config: AppConfig | None = None) -> None:
        self._make_dirs()
        atomic_write_text(self.project_file, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        if config is not None:
            atomic_write_text(self.config_file, json.dumps(config_as_dict(config), ensure_ascii=False, indent=2) + "\n")

    def payload(self) -> dict[str, Any]:
        return self._read_payload()

    def read_config(self) -> AppConfig:
        """Load the immutable configuration snapshot stored with the project."""

        if not self.config_file.is_file():
            return default_config()
        try:
            value = json.loads(self.config_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(f"Could not read project configuration: {self.config_file}: {exc}") from exc
        try:
            return config_from_dict(value)
        except (TypeError, ValueError) as exc:
            raise ProjectError(f"Invalid project configuration: {self.config_file}: {exc}") from exc

    def source_path(self) -> Path:
        payload = self._read_payload()
        try:
            return Path(payload["source"]["path"])
        except (KeyError, TypeError) as exc:
            raise ProjectError("Project is missing source.path") from exc

    def verify_source(self, *, strict: bool = True) -> SourceVerification:
        payload = self._read_payload()
        source = payload.get("source") if isinstance(payload.get("source"), dict) else {}
        path = Path(str(source.get("path", "")))
        recorded = str(source.get("sha256", ""))
        exists = path.is_file()
        current = sha256_file(path) if exists else None
        verification = SourceVerification(
            path=str(path),
            recorded_sha256=recorded,
            current_sha256=current,
            unchanged=bool(exists and recorded and current == recorded),
            exists=exists,
        )
        if strict and not verification.unchanged:
            reason = "missing" if not exists else "checksum changed"
            raise SourceChangedError(f"Source validation failed ({reason}): {path}")
        return verification

    def update_probe(self, probe: MediaProbe) -> None:
        payload = self._read_payload()
        self.verify_source(strict=True)
        payload["probe"] = probe.to_dict()
        payload["updated_at"] = _now()
        self._write_payload(payload)
        atomic_write_text(
            self.analysis_dir / "probe.json",
            json.dumps(probe.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )

    def record_stage(self, name: str, value: Any) -> None:
        if not name or "/" in name or "\\" in name:
            raise ProjectError("Stage name must be a simple relative key.")
        payload = self._read_payload()
        self.verify_source(strict=True)
        stages = payload.setdefault("stages", {})
        if not isinstance(stages, dict):
            raise ProjectError("Project stages must be an object.")
        stages[name] = value
        payload["updated_at"] = _now()
        self._write_payload(payload)
