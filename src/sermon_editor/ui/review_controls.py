"""Review mode, rate, and decision controls."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QPushButton, QWidget

from ..review.play_queue import ReviewMode
from ..review.playback_rate import ALLOWED_PLAYBACK_RATES
from .i18n import mode_label


class ReviewControls(QWidget):
    modeChanged = Signal(str)
    rateChanged = Signal(float)
    approveClicked = Signal()
    rejectClicked = Signal()
    resetClicked = Signal()
    approveSafeClicked = Signal()
    previousClicked = Signal()
    nextClicked = Signal()
    loopChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.mode = QComboBox(self)
        for mode in ReviewMode:
            self.mode.addItem(mode_label(mode.value), mode.value)
        self.mode.setCurrentIndex(self.mode.findData(ReviewMode.REVIEW_ONLY.value))
        self.rate = QComboBox(self)
        for value in ALLOWED_PLAYBACK_RATES:
            self.rate.addItem(f"{value:g}x", value)
        self.rate.setCurrentText("1.5x")
        self.previous = QPushButton("이전", self)
        self.next = QPushButton("다음", self)
        self.approve = QPushButton("승인 (A)", self)
        self.reject = QPushButton("거부 (R)", self)
        self.reset = QPushButton("초기화 (U)", self)
        self.approve_safe = QPushButton("안전한 항목 모두 승인", self)
        self.loop = QCheckBox("후보 반복 재생", self)
        layout = QHBoxLayout(self)
        for widget in (self.mode, self.rate, self.previous, self.next, self.approve, self.reject, self.reset, self.approve_safe, self.loop):
            layout.addWidget(widget)
        self.mode.currentIndexChanged.connect(lambda: self.modeChanged.emit(str(self.mode.currentData())))
        self.rate.currentIndexChanged.connect(lambda: self.rateChanged.emit(float(self.rate.currentData())))
        self.previous.clicked.connect(self.previousClicked)
        self.next.clicked.connect(self.nextClicked)
        self.approve.clicked.connect(self.approveClicked)
        self.reject.clicked.connect(self.rejectClicked)
        self.reset.clicked.connect(self.resetClicked)
        self.approve_safe.clicked.connect(self.approveSafeClicked)
        self.loop.toggled.connect(self.loopChanged)
