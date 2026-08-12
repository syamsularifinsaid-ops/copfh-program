"""Minimal waveform and candidate timeline widget."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ..analysis.waveform import WaveformFeatures


class WaveformView(QWidget):
    positionSelected = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.features: WaveformFeatures | None = None
        self.events: list[dict[str, Any]] = []
        self.setMinimumHeight(120)
        self.setAutoFillBackground(False)

    def load_cache(self, path: str | Path) -> None:
        self.features = WaveformFeatures.load(path)
        self.update()

    def set_events(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151922"))
        if not self.features or not self.features.rms:
            painter.setPen(QColor("#aab2c0"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "파형 캐시를 사용할 수 없습니다")
            return
        width = max(1, self.width())
        height = self.height()
        mid = height // 2
        painter.setPen(QPen(QColor("#5a677b"), 1))
        painter.drawLine(0, mid, width, mid)
        painter.setPen(QPen(QColor("#57c7ff"), 1))
        for x in range(width):
            index = min(len(self.features.rms) - 1, round(x / width * len(self.features.rms)))
            amplitude = min(1.0, self.features.rms[index] * 3.0)
            painter.drawLine(x, mid - round(amplitude * mid * 0.9), x, mid + round(amplitude * mid * 0.9))
        duration = max(self.features.duration_seconds, 1e-6)
        for item in self.events:
            start = item.get("refined_start")
            end = item.get("refined_end")
            if start is None or end is None:
                nested = item.get("event", {})
                start = nested.get("raw_start")
                end = nested.get("raw_end")
            if start is None or end is None:
                continue
            left = round(float(start) / duration * width)
            right = max(left + 1, round(float(end) / duration * width))
            decision = str(item.get("decision", "KEEP"))
            color = QColor("#e38b8b") if decision == "REVIEW" else QColor("#e1b85c") if decision == "AUTO_CUT" else QColor("#6f7c8f")
            painter.fillRect(left, 0, right - left, height, QColor(color.red(), color.green(), color.blue(), 65))

    def mousePressEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if self.features and self.width() > 0:
            self.positionSelected.emit(float(event.position().x() / self.width() * self.features.duration_seconds))
