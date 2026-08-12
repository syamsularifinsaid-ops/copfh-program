"""Dialog for preparing two independently movable OBS Bible cards."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
)


class BibleOverlayDialog(QDialog):
    """Collect two one-verse references and stable OBS card dimensions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OBS 성경 카드 만들기")
        self.resize(620, 560)

        self.main_reference = QLineEdit(self)
        self.main_reference.setPlaceholderText("예: 마태복음 4:23")
        self.reference_reference = QLineEdit(self)
        self.reference_reference.setPlaceholderText("예: 신명기 8:3")

        self.main_text = QPlainTextEdit(self)
        self.main_text.setPlaceholderText("비워 두면 설정된 마제스티 성경에서 조회합니다.")
        self.main_text.setFixedHeight(92)
        self.reference_text = QPlainTextEdit(self)
        self.reference_text.setPlaceholderText("비워 두면 설정된 마제스티 성경에서 조회합니다.")
        self.reference_text.setFixedHeight(92)

        self.width = QSpinBox(self)
        self.width.setRange(240, 2000)
        self.width.setValue(480)
        self.height = QSpinBox(self)
        self.height.setRange(320, 2000)
        self.height.setValue(720)

        form = QFormLayout()
        form.addRow("본문 구절 (한 절)", self.main_reference)
        form.addRow("참조 구절 (한 절)", self.reference_reference)
        form.addRow("본문 직접 입력 (선택)", self.main_text)
        form.addRow("참조 직접 입력 (선택)", self.reference_text)
        form.addRow("카드 너비(px)", self.width)
        form.addRow("카드 높이(px)", self.height)

        help_label = QLabel(
            "두 카드는 위치가 고정되지 않은 투명 브라우저 소스로 생성됩니다. "
            "본문·참조 구절은 각각 정확히 한 절만 입력하세요.",
            self,
        )
        help_label.setWordWrap(True)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(help_label)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def values(self) -> dict[str, object]:
        return {
            "main_reference": self.main_reference.text().strip(),
            "reference_reference": self.reference_reference.text().strip(),
            "main_text": self.main_text.toPlainText().strip(),
            "reference_text": self.reference_text.toPlainText().strip(),
            "width": self.width.value(),
            "height": self.height.value(),
        }

