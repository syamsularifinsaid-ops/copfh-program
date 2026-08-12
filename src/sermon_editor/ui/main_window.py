"""Functional Phase 7 review window."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from threading import Event, Thread
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..batch.jobs import BatchRunner, scan_media_files
from ..analysis.pipeline import AnalysisPipeline
from ..analysis.asr import Transcript
from ..analysis.sed import DisabledSEDAdapter
from ..analysis.waveform import WaveformError, WaveformFeatures, build_and_save_waveform_cache
from ..config import default_config
from ..export.bible import BibleCitationEngine
from ..export.chapters import generate_chapters, write_chapters
from ..export.obs_overlay import resolve_overlay_verse, write_obs_overlay_bundle
from ..export.srt import transcript_to_edited_cues, transcript_to_source_cues, write_srt
from ..export.xml import write_fcp_xml
from ..media.ffmpeg import extract_analysis_audio, run_media_command_atomic
from ..media.probe import probe_file, probe_payload
from ..media.render import RenderError, build_render_plan, execute_render
from ..media.validate import validate_output
from ..media.vfr import build_vfr_plan
from ..project.store import ProjectStore
from ..project.timeline import TimestampMap, build_keep_ranges
from ..review.play_queue import ReviewMode
from ..review.session import ReviewSession
from ..utils.paths import atomic_write_text, sha256_file
from .preview import VideoPreview
from .bible_overlay_dialog import BibleOverlayDialog
from .chapter_editor import ChapterEditorDialog
from .i18n import (
    alignment_error_label,
    batch_state_label,
    decision_label,
    event_type_label,
    reason_labels,
    user_state_label,
)
from .review_controls import ReviewControls
from .waveform_view import WaveformView


class MainWindow(QMainWindow):
    def __init__(self, project: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("설교 자동 편집기")
        self.resize(1400, 900)
        self.store: ProjectStore | None = None
        self.session: ReviewSession | None = None
        self.current_probe = None
        self.current_config = default_config()
        self.queue = []
        self.queue_index = -1
        self.loop_current = False
        self.review_context_before = 2.0
        self.review_context_after = 2.0
        self.preview = VideoPreview(self)
        self.waveform = WaveformView(self)
        self.controls = ReviewControls(self)
        self.table = QTableWidget(self)
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(
            ("유형", "시작", "종료", "판단", "사용자 상태", "신뢰도", "사유")
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.status = QLabel(".sermonedit 프로젝트를 열어 시작하세요.", self)
        self.render_button = QPushButton("편집 영상 렌더링", self)
        self.cancel_render_button = QPushButton("렌더링 취소", self)
        self.proxy_button = QPushButton("CFR 프록시 만들기", self)
        self.export_srt_button = QPushButton("SRT 내보내기", self)
        self.obs_overlay_button = QPushButton("OBS 성경 카드", self)
        self.export_xml_button = QPushButton("XML 내보내기", self)
        self.chapters_button = QPushButton("챕터 내보내기", self)
        self.doctor_button = QPushButton("진단", self)
        self.batch_button = QPushButton("일괄 분석", self)
        self.batch_without_sed_button = QPushButton("일괄 분석 (음성 이벤트 제외)", self)
        self.batch_cancel_button = QPushButton("일괄 처리 취소", self)
        self.open_button = QPushButton("프로젝트 열기", self)
        self.open_source_button = QPushButton("영상 열기", self)
        self.analyze_button = QPushButton("분석 시작", self)
        self.analyze_without_sed_button = QPushButton("분석 시작 (음성 이벤트 제외)", self)
        self.render_button.setEnabled(False)
        self.cancel_render_button.setEnabled(False)
        self.proxy_button.setEnabled(False)
        self.export_srt_button.setEnabled(False)
        self.obs_overlay_button.setEnabled(False)
        self.export_xml_button.setEnabled(False)
        self.chapters_button.setEnabled(False)
        self.batch_cancel_button.setEnabled(False)
        self.active_batch: BatchRunner | None = None
        self.batch_thread: Thread | None = None
        self.batch_progress_job = None
        self._batch_worker_state: dict[str, object] = {}
        self.analysis_thread: Thread | None = None
        self._analysis_worker_state: dict[str, object] = {}
        self.render_thread: Thread | None = None
        self._render_worker_state: dict[str, object] = {}
        self.render_cancel_event = Event()
        self._build_layout()
        self._connect_signals()
        self._install_shortcuts()
        self.review_timer = QTimer(self)
        self.review_timer.setInterval(100)
        self.review_timer.timeout.connect(self._enforce_review_context)
        self.review_timer.start()
        if project:
            if Path(project).is_file():
                self.load_source(project)
            else:
                self.load_project(project)

    def _build_layout(self) -> None:
        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.open_source_button)
        top.addWidget(self.analyze_button)
        top.addWidget(self.analyze_without_sed_button)
        top.addWidget(self.render_button)
        top.addWidget(self.cancel_render_button)
        top.addWidget(self.proxy_button)
        top.addWidget(self.export_srt_button)
        top.addWidget(self.obs_overlay_button)
        top.addWidget(self.export_xml_button)
        top.addWidget(self.chapters_button)
        top.addWidget(self.doctor_button)
        top.addWidget(self.batch_button)
        top.addWidget(self.batch_without_sed_button)
        top.addWidget(self.batch_cancel_button)
        top.addStretch(1)
        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.addLayout(top)
        layout.addWidget(self.status)
        split = QSplitter(Qt.Orientation.Horizontal, root)
        left = QWidget(split)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self.preview, 4)
        left_layout.addWidget(self.waveform, 1)
        right = QWidget(split)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.controls)
        right_layout.addWidget(self.table, 1)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        layout.addWidget(split, 1)
        self.setCentralWidget(root)

    def _connect_signals(self) -> None:
        self.open_button.clicked.connect(self.open_project_dialog)
        self.open_source_button.clicked.connect(self.open_source_dialog)
        self.analyze_button.clicked.connect(lambda: self.analyze(use_sed=True))
        self.analyze_without_sed_button.clicked.connect(lambda: self.analyze(use_sed=False))
        self.render_button.clicked.connect(self.render)
        self.cancel_render_button.clicked.connect(self.cancel_render)
        self.proxy_button.clicked.connect(self.create_proxy)
        self.export_srt_button.clicked.connect(self.export_srt)
        self.obs_overlay_button.clicked.connect(self.export_obs_overlay)
        self.export_xml_button.clicked.connect(self.export_xml)
        self.chapters_button.clicked.connect(self.export_chapters)
        self.doctor_button.clicked.connect(self.show_diagnostics)
        self.batch_button.clicked.connect(lambda: self.batch_analyze(use_sed=True))
        self.batch_without_sed_button.clicked.connect(lambda: self.batch_analyze(use_sed=False))
        self.batch_cancel_button.clicked.connect(self.cancel_batch)
        self.controls.modeChanged.connect(self.refresh_queue)
        self.controls.rateChanged.connect(self.preview.set_rate)
        self.controls.previousClicked.connect(lambda: self.move_queue(-1))
        self.controls.nextClicked.connect(lambda: self.move_queue(1))
        self.controls.approveClicked.connect(lambda: self.set_current_state("APPROVED"))
        self.controls.rejectClicked.connect(lambda: self.set_current_state("REJECTED"))
        self.controls.resetClicked.connect(lambda: self.set_current_state("PENDING"))
        self.controls.approveSafeClicked.connect(self.approve_safe)
        self.controls.loopChanged.connect(self._set_loop_current)
        self.table.cellClicked.connect(lambda row, _column: self.select_row(row))
        self.waveform.positionSelected.connect(self.preview.seek_seconds)

    def _install_shortcuts(self) -> None:
        for key, callback in (
            ("A", lambda: self.set_current_state("APPROVED")),
            ("R", lambda: self.set_current_state("REJECTED")),
            ("U", lambda: self.set_current_state("PENDING")),
            ("N", lambda: self.move_queue(1)),
            ("P", lambda: self.move_queue(-1)),
            ("Space", self.preview.toggle_play),
        ):
            QShortcut(QKeySequence(key), self, activated=callback)

    def open_project_dialog(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, ".sermonedit 프로젝트 열기")
        if directory:
            self.load_project(directory)

    def open_source_dialog(self) -> None:
        source, _ = QFileDialog.getOpenFileName(
            self,
            "설교 영상 열기",
            "",
            "영상 파일 (*.mp4 *.mov *.mkv *.m4v);;모든 파일 (*.*)",
        )
        if source:
            self.load_source(source)

    def load_source(self, source: str | Path) -> None:
        try:
            source_path = Path(source).resolve()
            config = default_config()
            store = ProjectStore.for_source(source_path, suffix=config.project_suffix)
            if store.project_file.is_file():
                store = ProjectStore.load(store.directory)
                store.verify_source(strict=True)
                config = store.read_config()
            else:
                store = ProjectStore.create(source_path, probe=probe_file(source_path), config=config, directory=store.directory)
            self._ensure_analysis_inputs(store, config)
            self.load_project(store.directory)
        except Exception as exc:
            QMessageBox.critical(self, "영상 열기 실패", str(exc))

    @staticmethod
    def _ensure_analysis_inputs(store: ProjectStore, config) -> None:
        source_sha256 = sha256_file(store.source_path())
        audio = store.cache_dir / "analysis.wav"
        stages = store.payload().get("stages", {})
        audio_stage = stages.get("analysis_audio") if isinstance(stages, dict) else None
        try:
            audio_current = (
                audio.is_file()
                and isinstance(audio_stage, dict)
                and audio_stage.get("source_sha256") == source_sha256
                and int(audio_stage.get("sample_rate", 0)) == int(config.waveform.sample_rate)
                and audio_stage.get("audio_sha256") == sha256_file(audio)
            )
        except (OSError, TypeError, ValueError):
            audio_current = False
        if not audio_current:
            extract_analysis_audio(store.source_path(), audio, sample_rate=config.waveform.sample_rate)
            store.record_stage(
                "analysis_audio",
                {
                    "path": str(audio),
                    "sample_rate": config.waveform.sample_rate,
                    "source_sha256": source_sha256,
                    "audio_sha256": sha256_file(audio),
                },
            )
        waveform = store.analysis_dir / "waveform.json"
        waveform_current = False
        if waveform.is_file():
            try:
                features = WaveformFeatures.load(waveform)
                waveform_current = (
                    features.source_audio == str(audio.resolve())
                    and features.source_sha256 == sha256_file(audio)
                    and abs(features.hop_seconds - config.waveform.hop_seconds) <= 1e-6
                )
            except (OSError, ValueError, KeyError, WaveformError):
                waveform_current = False
        if not waveform_current:
            features = build_and_save_waveform_cache(audio, waveform, hop_seconds=config.waveform.hop_seconds)
            store.record_stage(
                "waveform",
                {
                    "path": str(waveform),
                    "frames": len(features.rms),
                    "source_audio_sha256": features.source_sha256,
                },
            )

    def analyze(self, *, use_sed: bool) -> None:
        if not self.store:
            QMessageBox.warning(self, "프로젝트 없음", "먼저 영상을 열어 주세요.")
            return
        if self.analysis_thread and self.analysis_thread.is_alive():
            return
        if self.batch_thread and self.batch_thread.is_alive():
            QMessageBox.warning(self, "작업 중", "일괄 분석이 이미 실행 중입니다.")
            return
        try:
            config = self.store.read_config()
            sed = None
            if not use_sed:
                config = replace(config, sed=replace(config.sed, backend="disabled"))
                sed = DisabledSEDAdapter()
            self.status.setText("로컬 분석 중입니다. 긴 설교 영상은 시간이 걸릴 수 있습니다...")
            store = self.store
            self._analysis_worker_state = {}
            self._set_background_analysis_busy(True)
            self.analysis_thread = Thread(
                target=self._analysis_worker,
                args=(store, config, sed, self._analysis_worker_state),
                name="sermon-editor-analysis",
                daemon=True,
            )
            self.analysis_thread.start()
            QTimer.singleShot(100, self._poll_analysis)
        except Exception as exc:
            self._set_background_analysis_busy(False)
            QMessageBox.critical(self, "분석 실패", str(exc))

    @staticmethod
    def _analysis_worker(store: ProjectStore, config, sed, state: dict[str, object]) -> None:
        # This method is intentionally free of Qt calls; model work must never
        # touch widgets from the worker thread.
        try:
            AnalysisPipeline(sed=sed, config=config).run(store)
        except Exception as exc:
            state["error"] = exc

    def _poll_analysis(self) -> None:
        thread = self.analysis_thread
        if thread is None:
            return
        if thread.is_alive():
            QTimer.singleShot(100, self._poll_analysis)
            return
        self.analysis_thread = None
        self._set_background_analysis_busy(False)
        error = getattr(self, "_analysis_worker_state", {}).get("error")
        self._analysis_worker_state = {}
        if error is not None:
            QMessageBox.critical(self, "분석 실패", str(error))
        if self.store is not None:
            self.load_project(self.store.directory)

    def _set_background_analysis_busy(self, busy: bool) -> None:
        buttons = (
            self.open_button,
            self.open_source_button,
            self.analyze_button,
            self.analyze_without_sed_button,
            self.render_button,
            self.proxy_button,
            self.export_srt_button,
            self.obs_overlay_button,
            self.export_xml_button,
            self.chapters_button,
            self.batch_button,
            self.batch_without_sed_button,
        )
        for button in buttons:
            button.setEnabled(not busy)
        self.controls.setEnabled(not busy)
        self.table.setEnabled(not busy)
        if not busy:
            self.render_button.setEnabled(self.session is not None)
            self.proxy_button.setEnabled(
                bool(
                    self.current_probe
                    and self.current_probe.frame_rate.classification in {"VFR", "UNKNOWN"}
                    and self.current_config.media.create_cfr_preview_proxy_for_vfr
                )
            )
            self.export_srt_button.setEnabled(
                bool(self.session and self.store and (self.store.analysis_dir / "transcript.json").is_file())
            )
            self.obs_overlay_button.setEnabled(self.store is not None)
            self.export_xml_button.setEnabled(self.session is not None)
            self.chapters_button.setEnabled(
                bool(self.session and self.store and (self.store.analysis_dir / "transcript.json").is_file())
            )

    def load_project(self, directory: str | Path) -> None:
        try:
            store = ProjectStore.load(directory)
            store.verify_source(strict=True)
            config = store.read_config()
            # A project may have been created by the CLI and opened directly
            # through the launcher before any analysis inputs were materialized.
            # Keep the GUI's direct-project path equivalent to Open video.
            self._ensure_analysis_inputs(store, config)
            session = ReviewSession.load(store) if (store.analysis_dir / "timeline.json").is_file() else None
        except Exception as exc:
            QMessageBox.critical(self, "프로젝트 열기 실패", str(exc))
            return
        self.store = store
        self.session = session
        self._set_background_analysis_busy(False)
        self.current_probe = self._probe_for_store(store)
        self.current_config = config
        self.review_context_before = config.review.context_before_seconds
        self.review_context_after = config.review.context_after_seconds
        if config.review.default_mode in {mode.value for mode in ReviewMode}:
            mode_index = self.controls.mode.findData(config.review.default_mode)
            if mode_index >= 0:
                self.controls.mode.setCurrentIndex(mode_index)
        if any(
            abs(float(self.controls.rate.itemData(index)) - config.review.default_rate) <= 1e-6
            for index in range(self.controls.rate.count())
        ):
            self.controls.rate.setCurrentText(f"{config.review.default_rate:g}x")
        source = store.source_path()
        self.preview.set_source(source)
        cache = store.analysis_dir / "waveform.json"
        if cache.is_file():
            self.waveform.load_cache(cache)
        self.waveform.set_events(session.events if session else [])
        self.refresh_table()
        self.refresh_queue()
        self.render_button.setEnabled(session is not None)
        self.export_srt_button.setEnabled(session is not None and (store.analysis_dir / "transcript.json").is_file())
        self.obs_overlay_button.setEnabled(True)
        self.export_xml_button.setEnabled(session is not None)
        self.chapters_button.setEnabled(session is not None and (store.analysis_dir / "transcript.json").is_file())
        is_vfr = bool(
            self.current_probe
            and self.current_probe.frame_rate.classification in {"VFR", "UNKNOWN"}
        )
        self.proxy_button.setEnabled(
            is_vfr and config.media.create_cfr_preview_proxy_for_vfr
        )
        alignment_suffix = self._alignment_status_suffix(store)
        if session:
            suffix = (" [VFR/UNKNOWN: CFR 프록시 권장]" if is_vfr else "") + alignment_suffix
            self.status.setText(f"프로젝트 열림: {store.directory}{suffix}")
        else:
            suffix = (" [VFR/UNKNOWN: CFR 프록시 권장]" if is_vfr else "") + alignment_suffix
            self.status.setText(f"분석 준비 완료: {store.directory}{suffix}")

    @staticmethod
    def _probe_for_store(store: ProjectStore):
        stored = store.payload().get("probe")
        if isinstance(stored, dict) and isinstance(stored.get("raw"), dict):
            return probe_payload(stored["raw"], store.source_path())
        return probe_file(store.source_path())

    @staticmethod
    def _alignment_status_suffix(store: ProjectStore) -> str:
        """Expose the persisted alignment/fallback state in the window status bar."""

        path = store.analysis_dir / "alignment.json"
        if not path.is_file():
            return " [WhisperX 기본 정렬; 정렬 대기 중]"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return " [정렬 상태를 확인할 수 없음]"
        if not isinstance(value, dict):
            return " [정렬 상태를 확인할 수 없음]"
        status = str(value.get("status") or "UNKNOWN")
        if value.get("fallback_used"):
            detail = alignment_error_label(value.get("error") or status)
            return f" [WhisperX 실패 → faster-whisper 대체: {detail}]"
        if status == "PASS":
            return " [WhisperX 정렬 완료]"
        if status == "PARTIAL":
            return " [WhisperX 부분 정렬]"
        if value.get("enabled") is False:
            return " [WhisperX 사용 안 함; faster-whisper 시간 정보 사용]"
        if str(value.get("requested_backend") or "").lower() in {"none", "identity", "disabled", "off"}:
            return " [faster-whisper 시간 정보 사용]"
        return f" [정렬 상태: {status}]"

    def refresh_table(self) -> None:
        if not self.session:
            self.table.setRowCount(0)
            return
        events = self.session.events
        self.table.setRowCount(len(events))
        for row, event in enumerate(events):
            nested = event.get("event", {})
            values = (
                event_type_label(str(nested.get("type", ""))),
                f"{float(event.get('refined_start') or nested.get('raw_start', 0.0)):.3f}",
                f"{float(event.get('refined_end') or nested.get('raw_end', 0.0)):.3f}",
                decision_label(str(event.get("decision", ""))),
                user_state_label(str(nested.get("user_state", "PENDING"))),
                f"{float(nested.get('confidence', 0.0)):.2f}",
                reason_labels(event.get("reason_codes", [])),
            )
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
        self.table.resizeColumnsToContents()

    def _timestamp_map(self) -> TimestampMap:
        if not self.store or not self.session or not self.current_probe:
            raise RuntimeError("완료된 프로젝트 타임라인이 필요합니다.")
        duration = float(self.current_probe.duration_seconds or 0.0)
        if duration <= 0:
            raise RuntimeError("프로젝트 영상 길이 정보가 없습니다.")
        removals = [
            (float(event["refined_start"]), float(event["refined_end"]))
            for event in self.session.events
            if event.get("effective_remove")
            and event.get("refined_start") is not None
            and event.get("refined_end") is not None
        ]
        return TimestampMap.from_keep_ranges(duration, build_keep_ranges(duration, removals))

    def export_srt(self) -> None:
        if not self.store or not self.session:
            return
        try:
            transcript = Transcript.load(self.store.analysis_dir / "transcript.json")
            mapping = self._timestamp_map()
            source_path = self.store.exports_dir / "source.srt"
            edited_path = self.store.exports_dir / "edited.srt"
            source_cues = transcript_to_source_cues(transcript)
            edited_cues = transcript_to_edited_cues(transcript, mapping)
            config = self.store.read_config()
            citation_count = 0
            if config.bible.enabled:
                if not config.bible.majesty_path:
                    raise RuntimeError("성경 인용 설정은 켜져 있지만 마제스티 본문 경로가 없습니다.")
                engine = BibleCitationEngine(
                    config.bible.majesty_path,
                    kjv_path=config.bible.kjv_path,
                    include_version_label=config.bible.include_version_label,
                    strict_parallel_keys=config.bible.strict_parallel_keys,
                )
                write_srt(self.store.exports_dir / "source.asr.srt", source_cues)
                write_srt(self.store.exports_dir / "edited.asr.srt", edited_cues)
                source_cues, source_citations = engine.annotate_cues(
                    source_cues, deduplicate=config.bible.deduplicate_references
                )
                edited_cues, edited_citations = engine.annotate_cues(
                    edited_cues, deduplicate=config.bible.deduplicate_references
                )
                citations_by_reference = {}
                for citation in (*source_citations, *edited_citations):
                    citations_by_reference.setdefault(citation.reference, citation.to_dict())
                citations = list(citations_by_reference.values())
                citation_count = len(citations)
                atomic_write_text(
                    self.store.exports_dir / "bible_citations.json",
                    json.dumps(
                        {
                            "display_corpus": str(engine.majesty_path),
                            "validation_corpus": str(engine.kjv_path) if engine.kjv_path else None,
                            "citations": citations,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                )
            write_srt(source_path, source_cues)
            write_srt(edited_path, edited_cues)
            message = f"생성된 파일:\n{source_path}\n{edited_path}"
            if citation_count:
                message += f"\n\n마제스티 성경 인용 {citation_count}개를 반영했습니다."
            QMessageBox.information(self, "SRT 내보내기 완료", message)
        except Exception as exc:
            QMessageBox.critical(self, "SRT 내보내기 실패", str(exc))

    def export_obs_overlay(self) -> None:
        if not self.store:
            QMessageBox.warning(self, "프로젝트 없음", "먼저 영상을 열어 주세요.")
            return
        dialog = BibleOverlayDialog(self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        values = dialog.values()
        main_reference = str(values["main_reference"])
        reference_reference = str(values["reference_reference"])
        if not main_reference or not reference_reference:
            QMessageBox.warning(self, "구절 입력 필요", "본문과 참조 구절을 각각 입력해 주세요.")
            return
        try:
            config = self.store.read_config()
            main_text = str(values["main_text"])
            reference_text = str(values["reference_text"])
            needs_engine = not (main_text and reference_text)
            engine = None
            if needs_engine:
                if not config.bible.majesty_path:
                    raise RuntimeError(
                        "직접 입력하지 않은 본문이 있어 마제스티 성경 경로가 필요합니다."
                    )
                engine = BibleCitationEngine(
                    config.bible.majesty_path,
                    kjv_path=config.bible.kjv_path,
                    include_version_label=config.bible.include_version_label,
                    strict_parallel_keys=config.bible.strict_parallel_keys,
                )
            main = resolve_overlay_verse(
                main_reference,
                label="본문 말씀",
                engine=engine,
                text=main_text,
            )
            reference = resolve_overlay_verse(
                reference_reference,
                label="참조 말씀",
                engine=engine,
                text=reference_text,
            )
            bundle = write_obs_overlay_bundle(
                self.store.exports_dir / "obs_bible_overlay",
                main=main,
                reference=reference,
                width=int(values["width"]),
                height=int(values["height"]),
            )
            self.store.record_stage(
                "obs_overlay",
                {
                    "output_dir": bundle.output_dir,
                    "width": bundle.width,
                    "height": bundle.height,
                    "main_reference": main.reference,
                    "reference_reference": reference.reference,
                    "main_source": main.source,
                    "reference_source": reference.source,
                    "main_html": bundle.main_html,
                    "reference_html": bundle.reference_html,
                    "preview_html": bundle.preview_html,
                },
            )
            self.status.setText(f"OBS 성경 카드 생성 완료: {bundle.output_dir}")
            QMessageBox.information(
                self,
                "OBS 성경 카드 생성 완료",
                f"본문 브라우저 소스:\n{bundle.main_html}\n\n"
                f"참조 브라우저 소스:\n{bundle.reference_html}\n\n"
                f"미리보기:\n{bundle.preview_html}\n\n"
                f"사용법:\n{bundle.readme_txt}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "OBS 성경 카드 생성 실패", str(exc))

    def export_xml(self) -> None:
        if not self.store or not self.session or not self.current_probe:
            return
        try:
            mapping = self._timestamp_map()
            video = self.current_probe.video_stream or {}
            fps = self.current_probe.frame_rate.nominal_fps or self.current_probe.frame_rate.average_fps or 30.0
            output = self.store.exports_dir / "timeline.xml"
            write_fcp_xml(
                output,
                source_path=self.store.source_path(),
                source_duration_seconds=float(self.current_probe.duration_seconds or 0.0),
                timestamp_map=mapping,
                fps=float(fps),
                width=int(video.get("width") or 1920),
                height=int(video.get("height") or 1080),
            )
            QMessageBox.information(self, "XML 내보내기 완료", str(output))
        except Exception as exc:
            QMessageBox.critical(self, "XML 내보내기 실패", str(exc))

    def export_chapters(self) -> None:
        if not self.store or not self.session:
            return
        try:
            transcript = Transcript.load(self.store.analysis_dir / "transcript.json")
            mapping = self._timestamp_map()
            chapters = generate_chapters(transcript, mapping)
            editor = ChapterEditorDialog(
                chapters,
                self,
                source_duration=mapping.source_duration,
                edited_duration=mapping.edited_duration,
            )
            if editor.exec() != ChapterEditorDialog.DialogCode.Accepted:
                return
            paths = write_chapters(self.store.exports_dir, editor.chapters())
            QMessageBox.information(self, "챕터 내보내기 완료", "\n".join(paths.values()))
        except Exception as exc:
            QMessageBox.critical(self, "챕터 내보내기 실패", str(exc))

    def show_diagnostics(self) -> None:
        try:
            from ..diagnostics import format_human_report, run_doctor

            QMessageBox.information(self, "진단 결과", format_human_report(run_doctor()))
        except Exception as exc:
            QMessageBox.critical(self, "진단 실패", str(exc))

    def batch_analyze(self, *, use_sed: bool) -> None:
        if self.analysis_thread and self.analysis_thread.is_alive():
            QMessageBox.warning(self, "작업 중", "분석이 이미 실행 중입니다.")
            return
        if self.batch_thread and self.batch_thread.is_alive():
            return
        directory = QFileDialog.getExistingDirectory(self, "설교 폴더 선택")
        if not directory:
            return
        try:
            sources = scan_media_files(directory)
            if not sources:
                QMessageBox.information(self, "일괄 분석", "지원되는 영상 파일을 찾지 못했습니다.")
                return
            config = default_config()
            sed = None
            if not use_sed:
                config = replace(config, sed=replace(config.sed, backend="disabled"))
                sed = DisabledSEDAdapter()

            def analyze_one(source: Path) -> str:
                project = ProjectStore.for_source(source, suffix=config.project_suffix)
                if project.project_file.is_file():
                    project = ProjectStore.load(project.directory)
                    project.verify_source(strict=True)
                else:
                    project = ProjectStore.create(
                        source,
                        probe=probe_file(source),
                        config=config,
                        directory=project.directory,
                    )
                self._ensure_analysis_inputs(project, config)
                AnalysisPipeline(
                    sed=sed,
                    config=config,
                    cancel_event=runner.cancel_event,
                ).run(project)
                return str(project.directory)

            def on_progress(job) -> None:
                # Called from the worker thread; the main-thread poller reads
                # this immutable snapshot and updates Qt widgets safely.
                self.batch_progress_job = job

            runner = BatchRunner(
                analyze_one,
                state_path=Path(directory) / ".sermonedit-batch.json",
                progress_callback=on_progress,
            )
            runner.add_sources(sources)
            self.active_batch = runner
            self._batch_worker_state = {}
            self.batch_progress_job = None
            self._set_background_analysis_busy(True)
            self.batch_cancel_button.setEnabled(True)
            self.batch_thread = Thread(
                target=self._batch_worker,
                args=(runner, self._batch_worker_state),
                name="sermon-editor-batch",
                daemon=True,
            )
            self.batch_thread.start()
            QTimer.singleShot(100, self._poll_batch)
        except Exception as exc:
            self._set_background_analysis_busy(False)
            QMessageBox.critical(self, "일괄 분석 실패", str(exc))

    @staticmethod
    def _batch_worker(runner: BatchRunner, state: dict[str, object]) -> None:
        try:
            state["result"] = runner.run()
        except Exception as exc:
            state["error"] = exc

    def _poll_batch(self) -> None:
        thread = self.batch_thread
        if thread is None:
            return
        job = self.batch_progress_job
        if job is not None:
            self.status.setText(f"일괄 분석 {batch_state_label(job.state)}: {job.source}")
        if thread.is_alive():
            QTimer.singleShot(100, self._poll_batch)
            return
        runner = self.active_batch
        self.batch_thread = None
        self.active_batch = None
        self.batch_cancel_button.setEnabled(False)
        self._set_background_analysis_busy(False)
        if runner is None:
            return
        error = self._batch_worker_state.get("error")
        if error is not None:
            QMessageBox.critical(self, "일괄 분석 실패", str(error))
            return
        jobs = self._batch_worker_state.get("result", tuple(runner.jobs))
        completed = sum(1 for item in jobs if item.state.value == "review_ready")
        failed = sum(1 for item in jobs if item.state.value == "failed")
        QMessageBox.information(self, "일괄 분석 완료", f"검토 준비 완료: {completed}\n실패: {failed}")

    def cancel_batch(self) -> None:
        if self.active_batch is not None:
            self.active_batch.cancel()
            self.status.setText("일괄 분석 취소 중...")

    def create_proxy(self) -> None:
        if not self.store or not self.current_probe:
            return
        try:
            from ..diagnostics import inspect_ffmpeg, inspect_nvenc, nvenc_encoder_available

            ffmpeg_status = inspect_ffmpeg("ffmpeg")
            nvenc = inspect_nvenc(ffmpeg_status)
            if not nvenc_encoder_available(nvenc, "h264_nvenc"):
                raise RuntimeError("h264_nvenc를 사용할 수 없습니다. GUI 밖에서 소프트웨어 프록시를 명시적으로 선택하세요.")
            output = self.store.cache_dir / "preview_cfr.mp4"
            plan = build_vfr_plan(self.current_probe, output, preview_codec="h264_nvenc")
            if plan.command is None:
                if plan.classification == "UNKNOWN":
                    raise RuntimeError(
                        "프레임 레이트가 UNKNOWN이고 유효한 목표 FPS가 없어 CFR 미리보기를 안전하게 만들 수 없습니다."
                    )
                raise RuntimeError("원본이 VFR로 분류되지 않았습니다.")
            output.parent.mkdir(parents=True, exist_ok=True)
            source_sha256_before = sha256_file(self.store.source_path())
            def validate_proxy_candidate(candidate: Path) -> None:
                candidate_validation = validate_output(
                    candidate,
                    source=self.store.source_path(),
                    source_sha256_before=source_sha256_before,
                    require_cfr=True,
                )
                if not candidate_validation.valid:
                    raise RuntimeError(
                        "CFR 미리보기 검증 실패: " + "; ".join(candidate_validation.errors)
                    )

            run_media_command_atomic(
                plan.command,
                output,
                timeout=3600.0,
                validator=validate_proxy_candidate,
            )
            validation = validate_output(
                output,
                source=self.store.source_path(),
                source_sha256_before=source_sha256_before,
                require_cfr=True,
            )
            if not validation.valid:
                raise RuntimeError("CFR 미리보기 검증 실패: " + "; ".join(validation.errors))
            self.store.record_stage(
                "preview_proxy",
                {
                    "path": str(output),
                    "classification": plan.classification,
                    "target_fps": plan.target_fps,
                    "valid": validation.valid,
                    "av_delta_seconds": validation.av_delta_seconds,
                },
            )
            self.preview.set_source(output)
            self.status.setText(
                f"CFR 미리보기 준비 완료: {output} (A/V 차이 {validation.av_delta_seconds or 0.0:.3f}초)"
            )
        except Exception as exc:
            QMessageBox.critical(self, "CFR 프록시 실패", str(exc))

    def refresh_queue(
        self,
        _mode: str | None = None,
        *,
        preserve_event_id: str | None = None,
        fallback_index: int | None = None,
    ) -> None:
        if not self.session:
            self.queue = []
            self.queue_index = -1
            return
        previous_event_id = preserve_event_id or self._current_event_id()
        previous_index = self.queue_index if fallback_index is None else fallback_index
        mode = ReviewMode(str(_mode or self.controls.mode.currentData()))
        self.queue = self.session.queue(
            mode,
            context_before_seconds=self.review_context_before,
            context_after_seconds=self.review_context_after,
        )
        if not self.queue:
            self.queue_index = -1
        elif previous_event_id and any(item.event_id == previous_event_id for item in self.queue):
            self.queue_index = next(
                index for index, item in enumerate(self.queue) if item.event_id == previous_event_id
            )
        else:
            self.queue_index = max(0, min(len(self.queue) - 1, previous_index))
        if self.queue:
            self._seek_queue_item()

    def _seek_queue_item(self) -> None:
        if 0 <= self.queue_index < len(self.queue):
            item = self.queue[self.queue_index]
            self.preview.seek_seconds(item.play_start)
            self.status.setText(
                f"검토 {self.queue_index + 1}/{len(self.queue)}: {item.event_id} "
                f"{item.event_start:.3f}-{item.event_end:.3f}초"
            )

    def _set_loop_current(self, enabled: bool) -> None:
        self.loop_current = bool(enabled)

    def _enforce_review_context(self) -> None:
        if not self.queue or not (0 <= self.queue_index < len(self.queue)):
            return
        if self.preview.player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            return
        item = self.queue[self.queue_index]
        if self.preview.player.position() < round(item.play_end * 1000):
            return
        if self.loop_current:
            self.preview.seek_seconds(item.play_start)
            self.preview.player.play()
            return
        if self.queue_index + 1 < len(self.queue):
            self.move_queue(1)
            self.preview.player.play()
        else:
            self.preview.player.pause()

    def move_queue(self, delta: int) -> None:
        if not self.queue:
            return
        self.queue_index = max(0, min(len(self.queue) - 1, self.queue_index + delta))
        self._seek_queue_item()

    def select_row(self, row: int) -> None:
        if not self.session or row < 0 or row >= len(self.session.events):
            return
        event = self.session.events[row]
        start = event.get("refined_start") or event.get("event", {}).get("raw_start", 0.0)
        self.preview.seek_seconds(float(start))

    def _current_event_id(self) -> str | None:
        if not self.queue or not (0 <= self.queue_index < len(self.queue)):
            return None
        return self.queue[self.queue_index].event_id

    def set_current_state(self, state: str) -> None:
        if not self.session:
            return
        event_id = self._current_event_id()
        if not event_id:
            return
        previous_index = self.queue_index
        self.session.set_user_state(event_id, state)
        self.waveform.set_events(self.session.events)
        self.refresh_table()
        self.refresh_queue(preserve_event_id=event_id, fallback_index=previous_index)

    def approve_safe(self) -> None:
        if not self.session:
            return
        previous_event_id = self._current_event_id()
        previous_index = self.queue_index
        self.session.approve_all_safe()
        self.waveform.set_events(self.session.events)
        self.refresh_table()
        self.refresh_queue(preserve_event_id=previous_event_id, fallback_index=previous_index)

    def render(self) -> None:
        if not self.store or not self.session:
            QMessageBox.warning(self, "프로젝트 없음", "완료된 타임라인이 있는 프로젝트를 먼저 열어 주세요.")
            return
        if self.analysis_thread and self.analysis_thread.is_alive():
            QMessageBox.warning(self, "작업 중", "분석이 아직 실행 중입니다.")
            return
        if self.batch_thread and self.batch_thread.is_alive():
            QMessageBox.warning(self, "작업 중", "일괄 분석이 아직 실행 중입니다.")
            return
        if self.render_thread and self.render_thread.is_alive():
            return
        try:
            self.render_cancel_event.clear()
            self.render_button.setEnabled(False)
            self.cancel_render_button.setEnabled(True)
            payload = self.store.payload()
            probe = payload.get("probe") or {}
            duration = float(probe.get("duration_seconds") or 0.0)
            if duration <= 0:
                raise RenderError("프로젝트의 영상 길이 정보가 없습니다.")
            removals = []
            for event in self.session.events:
                if event.get("effective_remove") and event.get("refined_start") is not None:
                    removals.append((event["refined_start"], event["refined_end"]))
            keep = build_keep_ranges(duration, removals)
            output = self.store.exports_dir / "edited.mp4"
            frame_rate = probe.get("frame_rate") or {}
            classification = str(frame_rate.get("classification") or "UNKNOWN").upper()
            if classification == "UNKNOWN" and not self.current_config.media.vfr_render_to_cfr:
                raise RenderError(
                    "media.vfr_render_to_cfr가 꺼져 있어 UNKNOWN 프레임 레이트 영상을 렌더링할 수 없습니다."
                )
            is_vfr = classification in {"VFR", "UNKNOWN"} and self.current_config.media.vfr_render_to_cfr
            fps = frame_rate.get("average_fps") or frame_rate.get("nominal_fps")
            from ..diagnostics import inspect_ffmpeg, inspect_nvenc, nvenc_encoder_available

            ffmpeg_status = inspect_ffmpeg("ffmpeg")
            nvenc = inspect_nvenc(ffmpeg_status)
            plan = build_render_plan(
                self.store.source_path(),
                output,
                source_duration_seconds=duration,
                keep_ranges=keep,
                video_codec=self.current_config.media.video_codec,
                target_fps=float(fps) if fps else None,
                is_vfr_source=is_vfr,
                frame_rate_classification=classification,
                nvenc_available=nvenc_encoder_available(
                    nvenc, self.current_config.media.video_codec
                ),
            )
            source_sha256_before = sha256_file(self.store.source_path())
            self._render_worker_state = {
                "plan": plan,
                "source_sha256": source_sha256_before,
                "output_path": str(plan.output_path),
            }
            self._set_background_analysis_busy(True)
            self.cancel_render_button.setEnabled(True)
            self.render_thread = Thread(
                target=self._render_worker,
                args=(plan, source_sha256_before, self._render_worker_state),
                name="sermon-editor-render",
                daemon=True,
            )
            self.render_thread.start()
            QTimer.singleShot(100, self._poll_render)
        except Exception as exc:
            self._set_background_analysis_busy(False)
            self.cancel_render_button.setEnabled(False)
            QMessageBox.critical(self, "렌더링 실패", str(exc))

    def _render_worker(self, plan, source_sha256_before: str, state: dict[str, object]) -> None:
        started = time.perf_counter()
        try:
            validation = execute_render(
                plan,
                source_sha256_before=source_sha256_before,
                cancel_event=self.render_cancel_event,
                progress_callback=lambda progress: state.__setitem__("progress", progress),
            )
            state["validation"] = validation
        except Exception as exc:
            state["error"] = exc
        state["elapsed_seconds"] = max(0.0, time.perf_counter() - started)

    def _poll_render(self) -> None:
        thread = self.render_thread
        if thread is None:
            return
        progress = self._render_worker_state.get("progress")
        if isinstance(progress, (int, float)):
            self.status.setText(f"렌더링 중: {float(progress) * 100:.1f}%")
        if thread.is_alive():
            QTimer.singleShot(100, self._poll_render)
            return

        self.render_thread = None
        self.cancel_render_button.setEnabled(False)
        state = self._render_worker_state
        error = state.get("error")
        if error is not None:
            if self.render_cancel_event.is_set():
                self.status.setText("렌더링이 취소되었습니다.")
            else:
                QMessageBox.critical(self, "렌더링 실패", str(error))
            self._set_background_analysis_busy(False)
            return

        validation = state.get("validation")
        if validation is None or self.store is None:
            self._set_background_analysis_busy(False)
            QMessageBox.critical(self, "렌더링 실패", "검증 결과 없이 렌더링이 종료되었습니다.")
            return
        elapsed = float(state.get("elapsed_seconds") or 0.0)
        payload = self.store.payload()
        probe = payload.get("probe") or {}
        frame_rate = probe.get("frame_rate") or {}
        plan = state.get("plan")
        if plan is not None:
            self.store.record_stage(
                "render",
                {
                    "path": validation.output_path,
                    "valid": validation.valid,
                    "video_codec": plan.video_codec,
                    "audio_codec": plan.audio_codec,
                    "source_sha256": state.get("source_sha256"),
                    "av_delta_seconds": validation.av_delta_seconds,
                    "duration_seconds": validation.duration_seconds,
                    "elapsed_seconds": elapsed,
                    "realtime_factor": (
                        validation.duration_seconds / elapsed
                        if validation.duration_seconds is not None and elapsed
                        else None
                    ),
                    "frame_rate": frame_rate,
                },
            )
        self._set_background_analysis_busy(False)
        realtime_factor = (
            validation.duration_seconds / elapsed
            if validation.duration_seconds is not None and elapsed
            else None
        )
        av_delta = validation.av_delta_seconds
        self.status.setText(
            f"렌더링 및 검증 완료: {validation.output_path} "
            f"({elapsed:.3f}초, A/V 차이 {av_delta if av_delta is not None else 0.0:.3f}초)"
        )
        QMessageBox.information(
            self,
            "렌더링 완료",
            f"검증된 출력 파일:\n{validation.output_path}\n\n"
            f"렌더링 시간: {elapsed:.3f}초\n"
            f"실시간 배율: {realtime_factor:.3f}배\n"
            f"A/V 차이: {av_delta if av_delta is not None else 0.0:.3f}초\n"
            f"원본 변경 없음: {'예' if validation.source_unchanged else '아니오'}",
        )

    def _render_progress(self, progress: float) -> None:
        self._render_worker_state["progress"] = progress

    def cancel_render(self) -> None:
        if self.render_thread and self.render_thread.is_alive():
            self.render_cancel_event.set()
            self.status.setText("렌더링 취소 중...")
