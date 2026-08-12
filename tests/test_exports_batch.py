from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
import pytest

from sermon_editor.analysis.asr import Transcript, TranscriptSegment
from sermon_editor.batch.jobs import BatchRunner, BatchState, scan_media_files
from sermon_editor.export.chapters import (
    ChapterCandidate,
    generate_chapters,
    serialize_chapters_txt,
    validate_chapters,
)
from sermon_editor.export.xml import build_fcp_xml, write_fcp_xml
from sermon_editor.export.xml import frame_rate_from_fps
from sermon_editor.project.timeline import TimestampMap


def test_fcp_xml_escapes_source_path_and_serializes_keep_clips() -> None:
    mapping = TimestampMap.from_keep_ranges(10.0, [(0.0, 2.0), (3.0, 10.0)])
    xml = build_fcp_xml(
        source_path="C:/원본/설교 & 영상.mp4",
        source_duration_seconds=10.0,
        timestamp_map=mapping,
        fps=29.97,
        width=1920,
        height=1080,
    )
    root = ET.fromstring(xml)
    assert root.tag == "xmeml"
    assert len(root.findall(".//video/track/clipitem")) == 2
    assert "&amp;" in xml
    assert "encoding='utf-8'" in xml
    assert "TRUE" in xml
    assert len(root.findall(".//video/track/clipitem/link")) == 4
    assert len(root.findall(".//audio/track/clipitem/sourcetrack")) == 2


def test_fcp_xml_matches_golden_keep_range_fixture() -> None:
    mapping = TimestampMap.from_keep_ranges(10.0, [(0.0, 2.0), (3.0, 10.0)])
    generated = ET.fromstring(
        build_fcp_xml(
            source_path="C:/source/sermon.mp4",
            source_duration_seconds=10.0,
            timestamp_map=mapping,
            fps=30.0,
            width=1920,
            height=1080,
            sequence_name="Golden Sermon Timeline",
        )
    )
    fixture = ET.parse(Path(__file__).parent / "fixtures" / "fcp_xml_golden.xml").getroot()
    assert ET.tostring(generated, encoding="unicode") == ET.tostring(fixture, encoding="unicode")


def test_fcp_xml_writer_refuses_source_path(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    mapping = TimestampMap.from_keep_ranges(2.0, [(0.0, 2.0)])

    with pytest.raises(ValueError, match="source video"):
        write_fcp_xml(
            source,
            source_path=source,
            source_duration_seconds=2.0,
            timestamp_map=mapping,
            fps=30.0,
            width=320,
            height=180,
        )


def test_xml_frame_rate_rejects_unsupported_fractional_rate() -> None:
    with pytest.raises(ValueError, match="Unsupported non-integer XML frame rate"):
        frame_rate_from_fps(25.5)


def test_fcp_xml_uses_actual_ntsc_frame_rate_and_contiguous_edited_frames() -> None:
    mapping = TimestampMap.from_keep_ranges(2.0, [(0.0, 0.5), (0.75, 2.0)])
    root = ET.fromstring(
        build_fcp_xml(
            source_path="C:/source/sermon.mp4",
            source_duration_seconds=2.0,
            timestamp_map=mapping,
            fps=23.976,
            width=1920,
            height=1080,
        )
    )

    sequence = root.find("sequence")
    video_clips = root.findall(".//video/track/clipitem")
    assert sequence is not None
    assert sequence.findtext("duration") == "42"
    assert sequence.findtext("rate/timebase") == "24"
    assert sequence.findtext("rate/ntsc") == "TRUE"
    assert [(clip.findtext("start"), clip.findtext("end")) for clip in video_clips] == [
        ("0", "12"),
        ("12", "42"),
    ]
    assert [clip.findtext("duration") for clip in video_clips] == ["12", "30"]
    assert [clip.findtext("out") for clip in video_clips] == ["12", "48"]


def test_chapters_are_spaced_and_exportable() -> None:
    transcript = Transcript(
        segments=(
            TranscriptSegment("첫 장", 0.0, 2.0),
            TranscriptSegment("둘째 장", 20.0, 22.0),
            TranscriptSegment("셋째 장", 70.0, 72.0),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    chapters = generate_chapters(transcript, TimestampMap.from_keep_ranges(80.0, [(0, 80)]), minimum_spacing_seconds=30)
    assert [item.title for item in chapters] == ["첫 장", "셋째 장"]
    assert "0:00 첫 장" in serialize_chapters_txt(chapters)


def test_chapter_start_inside_removed_range_snaps_to_next_keep_range() -> None:
    transcript = Transcript(
        segments=(
            TranscriptSegment("삭제 구간 뒤 제목", 3.0, 3.5),
            TranscriptSegment("다음 제목", 6.0, 6.5),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    mapping = TimestampMap.from_keep_ranges(10.0, [(0.0, 2.0), (5.0, 10.0)])

    chapters = generate_chapters(transcript, mapping, minimum_spacing_seconds=0.0)

    snapped = next(item for item in chapters if item.title == "삭제 구간 뒤 제목")
    assert snapped.edited_seconds == 2.0
    assert snapped.source_seconds == 5.0
    assert all(0.0 <= item.edited_seconds < mapping.edited_duration for item in chapters)


def test_introduction_source_time_snaps_to_first_kept_source_range() -> None:
    transcript = Transcript(
        segments=(TranscriptSegment("뒤에서 시작", 6.0, 6.5),),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    mapping = TimestampMap.from_keep_ranges(10.0, [(5.0, 10.0)])

    chapters = generate_chapters(transcript, mapping, minimum_spacing_seconds=30.0)

    assert chapters[0].title == "Introduction"
    assert chapters[0].source_seconds == 5.0


def test_chapter_generation_rejects_negative_spacing() -> None:
    transcript = Transcript(
        segments=(TranscriptSegment("제목", 0.0, 1.0),),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    with pytest.raises(ValueError, match="finite and non-negative"):
        generate_chapters(
            transcript,
            TimestampMap.from_keep_ranges(2.0, [(0.0, 2.0)]),
            minimum_spacing_seconds=-1.0,
        )


def test_user_chapter_coordinates_are_bounded() -> None:
    with pytest.raises(ValueError, match="outside the edited duration"):
        validate_chapters(
            [
                # The helper accepts ChapterCandidate values; this entry is
                # intentionally represented as a real candidate for the bound
                # check rather than testing the UI parser.
                ChapterCandidate(1.0, 6.0, "Too late")
            ],
            source_duration=10.0,
            edited_duration=5.0,
        )


def test_batch_runner_is_sequential_and_cancelable(tmp_path) -> None:
    source = tmp_path / "a.mp4"
    source.write_bytes(b"x")
    seen = []
    runner = BatchRunner(lambda path: seen.append(path.name) or "project")
    runner.add_sources([source])
    result = runner.run()
    assert seen == ["a.mp4"]
    assert result[0].state == BatchState.REVIEW_READY
    canceled = BatchRunner(lambda path: "never")
    canceled.add_sources([source])
    canceled.cancel()
    assert canceled.run()[0].state == BatchState.CANCELED


def test_batch_runner_persists_and_resumes_review_ready_jobs(tmp_path) -> None:
    source = tmp_path / "a.mkv"
    source.write_bytes(b"x")
    state = tmp_path / "batch.json"
    calls = []
    first = BatchRunner(lambda path: calls.append(path.name) or "project-a", state_path=state)
    first.add_sources([source])
    assert first.run()[0].state == BatchState.REVIEW_READY
    resumed = BatchRunner(lambda path: calls.append("unexpected") or "project-b", state_path=state, resume=True)
    resumed.add_sources([source])
    assert resumed.run()[0].project == "project-a"
    assert calls == ["a.mkv"]


def test_batch_scan_skips_project_sidecar_media(tmp_path) -> None:
    source = tmp_path / "sermon.mp4"
    source.write_bytes(b"source")
    generated = tmp_path / "sermon.mp4.sermonedit" / "exports" / "edited.mp4"
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"generated")
    assert scan_media_files(tmp_path) == (source.resolve(),)


def test_batch_scan_of_project_root_does_not_reingest_exports(tmp_path) -> None:
    project = tmp_path / "sermon.mp4.sermonedit"
    generated = project / "exports" / "edited.mp4"
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"generated")

    assert scan_media_files(project) == ()


def test_batch_marks_inflight_cancellation_as_canceled(tmp_path) -> None:
    source = tmp_path / "a.mp4"
    source.write_bytes(b"x")
    holder = {}

    def analyze(_path):
        holder["runner"].cancel()
        raise RuntimeError("stop")

    runner = BatchRunner(analyze)
    holder["runner"] = runner
    runner.add_sources([source])
    result = runner.run()
    assert result[0].state == BatchState.CANCELED
    assert result[0].error and "Canceled" in result[0].error
