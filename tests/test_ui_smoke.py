from __future__ import annotations

import os
import json

import pytest


def test_alignment_error_label_hides_raw_python_diagnostics() -> None:
    from sermon_editor.ui.i18n import alignment_error_label

    assert alignment_error_label("No module named 'whisperx'") == "WhisperX 모듈이 설치되지 않았습니다"
    assert alignment_error_label("No module named 'torchcodec'") == "필요한 분석 모듈이 설치되지 않았습니다"


def test_review_window_user_labels_are_korean() -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sermon_editor.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    app.processEvents()

    assert window.windowTitle() == "설교 자동 편집기"
    assert window.open_button.text() == "프로젝트 열기"
    assert window.open_source_button.text() == "영상 열기"
    assert window.analyze_button.text() == "분석 시작"
    assert window.render_button.text() == "편집 영상 렌더링"
    assert window.obs_overlay_button.text() == "OBS 성경 카드"
    assert window.controls.previous.text() == "이전"
    assert window.controls.next.text() == "다음"
    assert window.controls.approve.text() == "승인 (A)"
    assert window.controls.reject.text() == "거부 (R)"
    assert window.controls.reset.text() == "초기화 (U)"
    assert window.controls.approve_safe.text() == "안전한 항목 모두 승인"
    assert window.controls.loop.text() == "후보 반복 재생"
    assert window.table.horizontalHeaderItem(0).text() == "유형"
    assert window.table.horizontalHeaderItem(6).text() == "사유"
    window.close()


def test_loading_a_project_directly_prepares_analysis_inputs(tmp_path, monkeypatch) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sermon_editor.media.probe import probe_payload
    from sermon_editor.project.store import ProjectStore
    from sermon_editor.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    source = tmp_path / "sermon.mp4"
    source.write_bytes(b"fixture-source")
    probe = probe_payload(
        {
            "format": {"format_name": "mp4", "duration": "1.0"},
            "streams": [],
        },
        source,
    )
    store = ProjectStore.create(source, probe=probe)
    calls: list[tuple[str, str]] = []

    def ensure_inputs(target_store, config) -> None:
        calls.append((str(target_store.directory), config.project_suffix))

    monkeypatch.setattr(MainWindow, "_ensure_analysis_inputs", staticmethod(ensure_inputs))
    window = MainWindow()
    window.load_project(store.directory)
    app.processEvents()

    assert calls == [(str(store.directory), ".sermonedit")]
    assert window.store is store or window.store.directory == store.directory
    window.close()


def test_review_ui_filters_candidates_changes_rate_and_persists_approval(tmp_path, monkeypatch) -> None:
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sermon_editor.media.probe import probe_payload
    from sermon_editor.project.store import ProjectStore
    from sermon_editor.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    source = tmp_path / "sermon.mp4"
    source.write_bytes(b"fixture-source")
    probe = probe_payload(
        {
            "format": {"format_name": "mp4", "duration": "5.0"},
            "streams": [],
        },
        source,
    )
    store = ProjectStore.create(source, probe=probe)
    (store.analysis_dir / "timeline.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "event": {
                            "id": "review-event",
                            "type": "filler",
                            "raw_start": 2.0,
                            "raw_end": 2.4,
                            "confidence": 0.75,
                            "user_state": "PENDING",
                        },
                        "decision": "REVIEW",
                        "refined_start": 1.95,
                        "refined_end": 2.45,
                        "reason_codes": ["REVIEW_ONLY_EVENT_TYPE"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Keep the test independent of FFmpeg and real media decoding; this test
    # exercises the review state machine and Qt wiring only.
    monkeypatch.setattr(MainWindow, "_ensure_analysis_inputs", staticmethod(lambda _store, _config: None))
    window = MainWindow()
    window.load_project(store.directory)
    app.processEvents()

    assert [item.event_id for item in window.queue] == ["review-event"]
    window.controls.mode.setCurrentIndex(window.controls.mode.findData("ALL"))
    app.processEvents()
    window.controls.rate.setCurrentText("4x")
    app.processEvents()
    assert window.preview.player.playbackRate() == 4.0
    assert window.controls.previous.text() == "이전"
    assert window.controls.approve.text() == "승인 (A)"

    window.set_current_state("APPROVED")
    app.processEvents()
    assert window.session is not None
    assert window.session.events[0]["event"]["user_state"] == "APPROVED"
    assert window.session.events[0]["effective_remove"] is True

    window.controls.mode.setCurrentIndex(window.controls.mode.findData("CUT_CANDIDATES_ONLY"))
    app.processEvents()
    assert [item.event_id for item in window.queue] == ["review-event"]
    window.controls.mode.setCurrentIndex(window.controls.mode.findData("REVIEW_ONLY"))
    app.processEvents()
    assert window.queue == []
    window.close()
