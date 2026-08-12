"""Logging setup shared by CLI and future desktop UI."""

from __future__ import annotations

import logging as stdlib_logging
from pathlib import Path


def configure_logging(level: str = "INFO", log_file: str | Path | None = None) -> stdlib_logging.Logger:
    """Configure process logging without shelling out or touching source media."""

    handlers: list[stdlib_logging.Handler] = [stdlib_logging.StreamHandler()]
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(stdlib_logging.FileHandler(log_path, encoding="utf-8"))

    stdlib_logging.basicConfig(
        level=getattr(stdlib_logging, level.upper(), stdlib_logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    return stdlib_logging.getLogger("sermon_editor")
