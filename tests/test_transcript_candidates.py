from __future__ import annotations

from sermon_editor.analysis.asr import TranscriptSegment, TranscriptWord
from sermon_editor.analysis.fillers import detect_fillers, detect_repeated_phrases, detect_repeated_words
from sermon_editor.analysis.retakes import detect_false_starts_and_retakes
from sermon_editor.analysis.silence import detect_long_silences


def test_long_silence_requires_waveform_and_no_vad_overlap() -> None:
    assert len(detect_long_silences([(0.0, 3.0)], [], minimum_seconds=2.5)) == 1
    assert detect_long_silences([(0.0, 3.0)], [(1.0, 1.1)], minimum_seconds=2.5) == ()


def test_fillers_and_repeated_word_are_candidates() -> None:
    words = (
        TranscriptWord(" 어", 0.1, 0.2),
        TranscriptWord(" 말씀", 0.3, 0.5),
        TranscriptWord(" 말씀", 0.6, 0.8),
    )
    fillers = detect_fillers(words)
    repeats = detect_repeated_words(words)
    assert fillers[0].type == "filler"
    assert repeats[0].type == "repeat"


def test_custom_multiword_phrase_is_a_review_candidate() -> None:
    words = (TranscriptWord("사실", 0.1, 0.2), TranscriptWord(" 말하자면", 0.25, 0.5))
    candidates = detect_fillers(words, custom_phrases=("사실 말하자면",))
    assert candidates[0].type == "custom_phrase"
    assert candidates[0].raw_start == 0.1
    assert candidates[0].raw_end == 0.5


def test_repeated_short_phrase_is_a_review_candidate() -> None:
    words = (
        TranscriptWord("오늘은", 0.0, 0.2),
        TranscriptWord("은혜", 0.25, 0.45),
        TranscriptWord("오늘은", 0.8, 1.0),
        TranscriptWord("은혜", 1.05, 1.25),
    )
    candidates = detect_repeated_phrases(words)
    assert candidates[0].type == "repeat"
    assert candidates[0].raw_start == 0.0
    assert candidates[0].raw_end == 1.25


def test_retake_is_review_candidate() -> None:
    segments = (
        TranscriptSegment("오늘은 은혜", 0.0, 1.0),
        TranscriptSegment("오늘은 은혜로운 말씀", 1.6, 2.8),
    )
    candidates = detect_false_starts_and_retakes(segments)
    assert candidates[0].type == "retake"


def test_short_single_token_restart_is_false_start_candidate() -> None:
    segments = (
        TranscriptSegment("주님", 0.0, 0.4),
        TranscriptSegment("주님 감사합니다", 0.8, 1.8),
    )
    candidates = detect_false_starts_and_retakes(segments)
    assert candidates[0].type == "false_start"
