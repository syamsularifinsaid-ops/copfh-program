from __future__ import annotations

import math
import struct
import wave

import pytest

from sermon_editor.analysis.waveform import build_waveform_features
from sermon_editor.decision.policy import (
    AutomaticDecision,
    CandidateEvent,
    DecisionEngine,
    UserState,
)
from sermon_editor.decision.protected_speech import build_protected_speech


def _audio(path) -> None:
    values = []
    for index in range(300):
        if 100 <= index < 130:
            value = int(0.35 * 32767 * math.sin(index * 0.9))
        elif 150 <= index < 250:
            value = int(0.20 * 32767 * math.sin(index * 0.25))
        else:
            value = 0
        values.append(value)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(1_000)
        handle.writeframes(struct.pack("<" + "h" * len(values), *values))


def test_protected_speech_is_vad_union_guarded_words() -> None:
    protected = build_protected_speech(
        [(1.0, 1.2)],
        [{"start": 1.25, "end": 1.4}],
        guard_seconds=0.1,
    )
    assert protected == [(1.0, 1.5)]


def test_nonfinite_word_timestamps_do_not_create_protected_intervals() -> None:
    assert build_protected_speech([], [{"start": 0.0, "end": float("inf")}]) == []


def test_decision_engine_autocuts_only_safe_high_confidence_cough(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    event = CandidateEvent.create(
        "cough", 0.100, 0.130, 0.95, detector="fixture-sed", model_version="fixture"
    )
    result = DecisionEngine().evaluate(event, waveform=waveform, protected_speech=[])
    assert result.decision == AutomaticDecision.AUTO_CUT
    assert result.effective_remove is True
    assert "NO_SPEECH_OVERLAP" in result.reason_codes
    serialized = result.to_dict()
    assert serialized["boundary_refinement"]["status"] == "PASS"
    assert serialized["boundary_refinement"]["quiet_margin_seconds"] > 0.0


def test_safe_padding_shrinks_before_protected_speech(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    event = CandidateEvent.create(
        "cough", 0.100, 0.130, 0.95, detector="fixture-sed", model_version="fixture"
    )
    result = DecisionEngine().evaluate(
        event,
        waveform=waveform,
        protected_speech=[(0.140, 0.250)],
    )
    assert result.decision == AutomaticDecision.AUTO_CUT
    assert result.boundary is not None
    assert result.boundary.padding_shrunk is True
    assert result.refined_speech_overlap_seconds == 0.0
    assert "PADDING_SHRUNK_FOR_SPEECH" in result.reason_codes


def test_speech_overlap_blocks_autocut_and_user_reject_wins(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    event = CandidateEvent.create(
        "cough", 0.120, 0.170, 0.99, detector="fixture-sed", model_version="fixture"
    )
    result = DecisionEngine().evaluate(event, waveform=waveform, protected_speech=[(0.150, 0.250)])
    assert result.decision == AutomaticDecision.REVIEW
    assert result.effective_remove is False
    assert result.with_user_state(UserState.REJECTED).effective_remove is False
    approved = result.with_user_state(UserState.APPROVED)
    assert approved.effective_remove is True
    assert "USER_APPROVED" in approved.reason_codes


def test_overlapping_protected_intervals_are_counted_once(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    event = CandidateEvent.create(
        "cough", 0.120, 0.170, 0.99, detector="fixture-sed", model_version="fixture"
    )
    result = DecisionEngine().evaluate(
        event,
        waveform=waveform,
        protected_speech=[(0.15, 0.25), (0.14, 0.20)],
    )
    assert result.raw_speech_overlap_seconds == pytest.approx(0.03)


def test_filler_is_review_only_and_low_score_is_keep(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    filler = CandidateEvent.create(
        "filler", 0.100, 0.130, 0.95, detector="asr", model_version="fixture"
    )
    low = CandidateEvent.create(
        "cough", 0.100, 0.130, 0.10, detector="sed", model_version="fixture"
    )
    medium = CandidateEvent.create(
        "cough", 0.100, 0.130, 0.30, detector="sed", model_version="fixture"
    )
    assert DecisionEngine().evaluate(filler, waveform=waveform, protected_speech=[]).decision == AutomaticDecision.REVIEW
    assert DecisionEngine().evaluate(low, waveform=waveform, protected_speech=[]).decision == AutomaticDecision.KEEP
    assert DecisionEngine().evaluate(medium, waveform=waveform, protected_speech=[]).decision == AutomaticDecision.REVIEW


def test_custom_policy_cannot_promote_transcript_event_to_auto_cut(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    filler = CandidateEvent.create(
        "filler", 0.100, 0.130, 0.99, detector="asr", model_version="fixture"
    )
    from sermon_editor.decision.policy import DecisionPolicy

    result = DecisionEngine(DecisionPolicy(auto_cut_types=("filler",))).evaluate(
        filler, waveform=waveform, protected_speech=[]
    )
    assert result.decision == AutomaticDecision.REVIEW


def test_review_only_speech_candidate_gets_boundary_for_explicit_human_approval(tmp_path) -> None:
    audio = tmp_path / "analysis.wav"
    _audio(audio)
    waveform = build_waveform_features(audio, hop_seconds=0.010)
    filler = CandidateEvent.create(
        "filler", 0.100, 0.130, 0.95, detector="asr", model_version="fixture"
    )

    result = DecisionEngine().evaluate(
        filler,
        waveform=waveform,
        protected_speech=[(0.090, 0.150)],
    )

    assert result.decision == AutomaticDecision.REVIEW
    assert result.refined_start is not None
    assert result.refined_end is not None
    assert result.refined_speech_overlap_seconds > 0.0
    assert result.with_user_state(UserState.APPROVED).effective_remove is True
