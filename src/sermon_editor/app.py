"""Application entry points reserved for the desktop UI."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _configure_ui_font(application) -> None:
    """Load a Windows Korean font so translated labels render reliably."""

    from PySide6.QtGui import QFont, QFontDatabase

    windows_dir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    font_path = windows_dir / "Fonts" / "malgun.ttf"
    if not font_path.is_file():
        return
    font_id = QFontDatabase.addApplicationFont(str(font_path))
    families = QFontDatabase.applicationFontFamilies(font_id)
    if families:
        application.setFont(QFont(families[0]))


def run(project: str | Path | None = None, alignment_python: str | Path | None = None) -> int:
    """Start the Qt review application."""

    try:
        from PySide6.QtWidgets import QApplication
        from .ui.main_window import MainWindow
    except ImportError as exc:
        raise RuntimeError("The UI requires the optional PySide6 dependency.") from exc
    application = QApplication.instance() or QApplication(sys.argv)
    _configure_ui_font(application)
    if alignment_python:
        os.environ["SERMON_EDITOR_WHISPERX_PYTHON"] = str(alignment_python)
    window = MainWindow(project)
    window.show()
    return application.exec()
