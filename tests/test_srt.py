from __future__ import annotations

from sermon_editor.analysis.asr import Transcript, TranscriptSegment, TranscriptWord
from sermon_editor.export.srt import (
    format_srt_timestamp,
    serialize_srt,
    transcript_to_edited_cues,
    transcript_to_source_cues,
)
from sermon_editor.project.timeline import TimestampMap


def test_srt_timestamp_rounding_and_source_export() -> None:
    assert format_srt_timestamp(3661.2345) == "01:01:01,234"
    transcript = Transcript(
        segments=(TranscriptSegment(" 안녕", 0.0, 1.0, (TranscriptWord(" 안녕", 0.1, 0.8),)),),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    cues = transcript_to_source_cues(transcript)
    assert cues[0].text == "안녕"
    assert "00:00:00,000 --> 00:00:01,000" in serialize_srt(cues)


def test_edited_srt_drops_removed_source_word_and_retimes_remaining() -> None:
    transcript = Transcript(
        segments=(
            TranscriptSegment(
                " 하나 둘 셋",
                0.0,
                3.0,
                (
                    TranscriptWord(" 하나", 0.0, 0.8),
                    TranscriptWord(" 둘", 1.0, 1.8),
                    TranscriptWord(" 셋", 2.0, 3.0),
                ),
            ),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    mapping = TimestampMap.from_keep_ranges(3.0, [(0.0, 1.0), (2.0, 3.0)])
    cues = transcript_to_edited_cues(transcript, mapping)
    assert len(cues) == 2
    assert [cue.text for cue in cues] == ["하나", "셋"]
    assert cues[1].start == 1.0
    assert cues[1].end == 2.0


def test_edited_srt_preserves_word_separation_when_tokens_have_no_leading_space() -> None:
    transcript = Transcript(
        segments=(
            TranscriptSegment(
                "하나 둘",
                0.0,
                1.0,
                (
                    TranscriptWord("하나", 0.0, 0.4),
                    TranscriptWord("둘", 0.5, 1.0),
                ),
            ),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    cues = transcript_to_edited_cues(
        transcript,
        TimestampMap.from_keep_ranges(1.0, [(0.0, 1.0)]),
    )
    assert cues[0].text == "하나 둘"
