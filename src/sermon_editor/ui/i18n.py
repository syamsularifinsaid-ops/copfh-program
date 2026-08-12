"""Korean labels for the review UI.

Persisted decisions, event types, and reason codes remain stable English
identifiers.  This module translates only user-facing labels so project files,
CLI output, and render logic remain backwards compatible.
"""

from __future__ import annotations


MODE_LABELS = {
    "ALL": "전체",
    "CUT_CANDIDATES_ONLY": "삭제 후보만",
    "REVIEW_ONLY": "검토 필요 항목만",
    "KEPT_ONLY": "유지 항목만",
}

EVENT_TYPE_LABELS = {
    "cough": "기침",
    "throat_clear": "헛기침",
    "silence": "긴 침묵",
    "filler": "필러",
    "repeat": "반복",
    "false_start": "말실수·재시작",
    "retake": "재촬영",
}

DECISION_LABELS = {
    "AUTO_CUT": "자동 삭제",
    "REVIEW": "검토",
    "KEEP": "유지",
}

USER_STATE_LABELS = {
    "PENDING": "대기",
    "APPROVED": "승인",
    "REJECTED": "거부",
}

BATCH_STATE_LABELS = {
    "pending": "대기",
    "probing": "미디어 확인 중",
    "analyzing": "분석 중",
    "review_ready": "검토 준비 완료",
    "failed": "실패",
    "canceled": "취소됨",
}

REASON_LABELS = {
    "LOW_EVENT_SCORE": "낮은 이벤트 점수",
    "MEDIUM_EVENT_SCORE": "중간 이벤트 점수",
    "HIGH_EVENT_SCORE": "높은 이벤트 점수",
    "RAW_SPEECH_OVERLAP": "원시 구간 발화 겹침",
    "REFINED_SPEECH_OVERLAP": "보정 구간 발화 겹침",
    "NO_SPEECH_OVERLAP": "발화 겹침 없음",
    "REVIEW_ONLY_EVENT_TYPE": "검토 전용 이벤트 유형",
    "WAVEFORM_BOUNDARY_SNAPPED": "파형 경계 보정",
    "WAVEFORM_REFINEMENT_FAILED": "파형 경계 보정 실패",
    "EVENT_TOO_LONG": "이벤트가 너무 김",
    "PADDING_SHRUNK_FOR_SPEECH": "발화 보호를 위해 여백 축소",
    "USER_APPROVED": "사용자 승인",
    "USER_REJECTED": "사용자 거부",
}


def mode_label(value: str) -> str:
    return MODE_LABELS.get(str(value), str(value))


def event_type_label(value: str) -> str:
    return EVENT_TYPE_LABELS.get(str(value), str(value))


def decision_label(value: str) -> str:
    return DECISION_LABELS.get(str(value), str(value))


def user_state_label(value: str) -> str:
    return USER_STATE_LABELS.get(str(value), str(value))


def batch_state_label(value: object) -> str:
    raw = getattr(value, "value", value)
    return BATCH_STATE_LABELS.get(str(raw), str(raw))


def reason_label(value: str) -> str:
    return REASON_LABELS.get(str(value), str(value))


def reason_labels(values: object) -> str:
    if not isinstance(values, (list, tuple)):
        return reason_label(str(values))
    return "; ".join(reason_label(str(value)) for value in values)


def alignment_error_label(value: object) -> str:
    """Turn common runtime errors into concise Korean UI messages.

    The original exception remains in the project log and alignment artifact;
    this helper only prevents raw Python/English diagnostics from leaking into
    the review window.
    """

    detail = str(value or "").replace("\n", " ").strip()
    lowered = detail.lower()
    if "no module named 'whisperx'" in lowered or 'no module named "whisperx"' in lowered:
        return "WhisperX 모듈이 설치되지 않았습니다"
    if "no module named" in lowered:
        return "필요한 분석 모듈이 설치되지 않았습니다"
    if "automatic downloads are disabled" in lowered:
        return "로컬 정렬 모델을 찾을 수 없습니다"
    if "model_dir does not exist" in lowered:
        return "로컬 정렬 모델 폴더를 찾을 수 없습니다"
    if len(detail) > 120:
        return detail[:117] + "..."
    return detail or "알 수 없는 정렬 오류"
