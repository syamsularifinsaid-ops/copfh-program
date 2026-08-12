from __future__ import annotations

import json

import pytest

from sermon_editor.project.store import ProjectStore, SourceChangedError
from sermon_editor.review.play_queue import ReviewMode, build_play_queue
from sermon_editor.review.session import ReviewSession


def _event(event_id: str, decision: str, state: str = "PENDING") -> dict:
    return {
        "event": {
            "id": event_id,
            "raw_start": 2.0,
            "raw_end": 2.4,
            "confidence": 0.9,
            "user_state": state,
        },
        "decision": decision,
        "refined_start": 1.95,
        "refined_end": 2.45,
        "reason_codes": ["HIGH_EVENT_SCORE"],
    }


def test_review_queue_modes_and_context() -> None:
    events = [
        _event("auto", "AUTO_CUT"),
        _event("review", "REVIEW"),
        _event("approved-review", "REVIEW", "APPROVED"),
        _event("keep", "KEEP"),
    ]
    cuts = build_play_queue(events, mode=ReviewMode.CUT_CANDIDATES_ONLY, duration_seconds=5.0)
    reviews = build_play_queue(events, mode=ReviewMode.REVIEW_ONLY, duration_seconds=5.0)
    kept = build_play_queue(events, mode=ReviewMode.KEPT_ONLY, duration_seconds=5.0)
    assert [item.event_id for item in cuts] == ["approved-review", "auto"]
    assert [item.event_id for item in reviews] == ["review"]
    assert [item.event_id for item in kept] == ["keep", "review"]
    assert cuts[0].play_start == 0.0
    assert cuts[0].play_end == 4.45


def test_review_session_persists_approve_reject_reset(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(source)
    store.payload()["probe"] = {"duration_seconds": 5.0}
    # write through the public project stage API so the project remains atomic
    store.record_stage("probe", {"duration_seconds": 5.0})
    timeline_path = store.analysis_dir / "timeline.json"
    timeline_path.write_text(json.dumps({"events": [_event("auto", "AUTO_CUT")] }), encoding="utf-8")
    session = ReviewSession.load(store)
    session.reject("auto")
    assert session.events[0]["event"]["user_state"] == "REJECTED"
    assert session.events[0]["effective_remove"] is False
    assert "USER_REJECTED" in session.events[0]["reason_codes"]
    session.reset("auto")
    assert session.events[0]["effective_remove"] is True
    assert "USER_REJECTED" not in session.events[0]["reason_codes"]
    session.approve("auto")
    assert "USER_APPROVED" in session.events[0]["reason_codes"]


def test_review_session_refuses_changed_source(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(source)
    (store.analysis_dir / "timeline.json").write_text(json.dumps({"events": []}), encoding="utf-8")
    source.write_bytes(b"changed")
    with pytest.raises(SourceChangedError, match="checksum changed"):
        ReviewSession.load(store)


def test_review_load_reconciles_stale_effective_remove_after_rejection(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(source)
    store.record_stage("probe", {"duration_seconds": 5.0})
    timeline_path = store.analysis_dir / "timeline.json"
    timeline_path.write_text(
        json.dumps(
            {
                "events": [
                    {
                        **_event("auto", "AUTO_CUT", "REJECTED"),
                        "effective_remove": True,
                    }
                ],
                "automatic_cuts": [[1.95, 2.45]],
            }
        ),
        encoding="utf-8",
    )

    session = ReviewSession.load(store)

    assert session.events[0]["effective_remove"] is False
    assert session.timeline["automatic_cuts"] == []
    persisted = json.loads(timeline_path.read_text(encoding="utf-8"))
    assert persisted["events"][0]["effective_remove"] is False


def test_approve_all_safe_does_not_reverse_explicit_rejection(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(source)
    store.record_stage("probe", {"duration_seconds": 5.0})
    timeline_path = store.analysis_dir / "timeline.json"
    timeline_path.write_text(
        json.dumps({"events": [_event("rejected", "AUTO_CUT", "REJECTED")]}),
        encoding="utf-8",
    )

    session = ReviewSession.load(store)

    assert session.approve_all_safe() == 0
    assert session.events[0]["event"]["user_state"] == "REJECTED"
    assert session.events[0]["effective_remove"] is False
