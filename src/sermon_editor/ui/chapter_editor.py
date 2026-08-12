"""Small local editor for generated YouTube chapter candidates."""

from __future__ import annotations

import math

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..export.chapters import ChapterCandidate, validate_chapters


class ChapterEditorDialog(QDialog):
    """Edit source/edited seconds and chapter names before export."""

    def __init__(
        self,
        chapters: tuple[ChapterCandidate, ...],
        parent=None,
        *,
        source_duration: float | None = None,
        edited_duration: float | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("YouTube 챕터 편집")
        self.resize(760, 420)
        self.source_duration = source_duration
        self.edited_duration = edited_duration
        self.table = QTableWidget(self)
        self.table.setColumnCount(3)
        self.table.setHorizontalHeaderLabels(("원본 시간(초)", "편집본 시간(초)", "제목"))
        self.table.setRowCount(len(chapters))
        for row, chapter in enumerate(chapters):
            self._set_row(row, chapter)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.add_button = QPushButton("챕터 추가", self)
        self.remove_button = QPushButton("선택 항목 삭제", self)
        self.add_button.clicked.connect(self._add_row)
        self.remove_button.clicked.connect(self._remove_selected)
        row_controls = QHBoxLayout()
        row_controls.addWidget(QLabel("프로젝트 타임라인 기준 원본·편집본 시간(초)입니다.", self))
        row_controls.addStretch(1)
        row_controls.addWidget(self.add_button)
        row_controls.addWidget(self.remove_button)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(row_controls)
        layout.addWidget(self.table, 1)
        layout.addWidget(buttons)

    def _set_row(self, row: int, chapter: ChapterCandidate) -> None:
        values = (
            f"{chapter.source_seconds:.3f}",
            f"{chapter.edited_seconds:.3f}",
            chapter.title,
        )
        for column, value in enumerate(values):
            self.table.setItem(row, column, QTableWidgetItem(value))

    def _add_row(self) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._set_row(row, ChapterCandidate(0.0, 0.0, "챕터"))
        self.table.setCurrentCell(row, 2)

    def _remove_selected(self) -> None:
        rows = sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def _read_chapters(self) -> tuple[ChapterCandidate, ...]:
        chapters: list[ChapterCandidate] = []
        for row in range(self.table.rowCount()):
            values = [self.table.item(row, column) for column in range(3)]
            if any(item is None for item in values):
                raise ValueError(f"챕터 {row + 1}행이 완성되지 않았습니다.")
            try:
                source_seconds = float(values[0].text().strip())
                edited_seconds = float(values[1].text().strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"챕터 {row + 1}행의 시간은 초 단위 숫자여야 합니다.") from exc
            title = " ".join(values[2].text().split())
            if not math.isfinite(source_seconds) or not math.isfinite(edited_seconds):
                raise ValueError(f"챕터 {row + 1}행에 유효하지 않은 시간이 있습니다.")
            if source_seconds < 0 or edited_seconds < 0:
                raise ValueError(f"챕터 {row + 1}행의 시간은 음수일 수 없습니다.")
            if not title:
                raise ValueError(f"챕터 {row + 1}행의 제목을 입력해야 합니다.")
            chapters.append(ChapterCandidate(source_seconds, edited_seconds, title))
        return tuple(sorted(chapters, key=lambda item: (item.edited_seconds, item.source_seconds)))

    def chapters(self) -> tuple[ChapterCandidate, ...]:
        chapters = self._read_chapters()
        if self.source_duration is None or self.edited_duration is None:
            return chapters
        return validate_chapters(
            chapters,
            source_duration=self.source_duration,
            edited_duration=self.edited_duration,
        )

    def accept(self) -> None:
        try:
            self._chapters = self.chapters()
        except ValueError as exc:
            QMessageBox.warning(self, "챕터 오류", str(exc))
            return
        super().accept()
