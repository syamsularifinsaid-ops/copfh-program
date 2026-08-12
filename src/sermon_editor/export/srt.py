"""Source and edited SRT export with source-time mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..analysis.asr import Transcript
from ..project.timeline import TimestampMap
from ..utils.paths import atomic_write_text


@dataclass(frozen=True)
class SRTCue:
    index: int
    start: float
    end: float
    text: str


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, round(float(seconds) * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def transcript_to_source_cues(transcript: Transcript) -> list[SRTCue]:
    cues: list[SRTCue] = []
    for segment in transcript.segments:
        if segment.end <= segment.start or not segment.text.strip():
            continue
        cues.append(SRTCue(len(cues) + 1, segment.start, segment.end, segment.text.strip()))
    return cues


def transcript_to_edited_cues(
    transcript: Transcript,
    timestamp_map: TimestampMap,
    *,
    max_join_gap_seconds: float = 0.35,
) -> list[SRTCue]:
    cues: list[SRTCue] = []
    for segment in transcript.segments:
        if segment.words:
            current: list[tuple[float, float, str]] = []
            for word in segment.words:
                text = word.text
                mapped_pieces = timestamp_map.map_interval(word.start, word.end)
                if not mapped_pieces:
                    if current:
                        _append_piece_cue(cues, current)
                        current = []
                    continue
                for mapped_start, mapped_end in mapped_pieces:
                    if mapped_end > mapped_start and text.strip():
                        piece = (mapped_start, mapped_end, text)
                        if current and piece[0] - current[-1][1] > max_join_gap_seconds:
                            _append_piece_cue(cues, current)
                            current = []
                        current.append(piece)
            if current:
                _append_piece_cue(cues, current)
        else:
            for mapped_start, mapped_end in timestamp_map.map_interval(segment.start, segment.end):
                if mapped_end > mapped_start and segment.text.strip():
                    cues.append(SRTCue(len(cues) + 1, mapped_start, mapped_end, segment.text.strip()))
    return [SRTCue(index + 1, cue.start, cue.end, cue.text) for index, cue in enumerate(cues)]


def _append_piece_cue(cues: list[SRTCue], pieces: list[tuple[float, float, str]]) -> None:
    if not pieces:
        return
    text = ""
    no_leading_space = ",.!?;:%)]}，。！？、」』”’"
    for _start, _end, raw_text in pieces:
        value = str(raw_text)
        stripped = value.strip()
        if not stripped:
            continue
        if not text:
            text = stripped
        elif stripped[0] in no_leading_space:
            text += stripped
        elif value[:1].isspace() or text[-1:].isspace():
            text += value
        else:
            text += " " + stripped
    text = text.strip()
    if text:
        cues.append(SRTCue(len(cues) + 1, pieces[0][0], pieces[-1][1], text))


def serialize_srt(cues: list[SRTCue]) -> str:
    blocks = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n{format_srt_timestamp(cue.start)} --> {format_srt_timestamp(cue.end)}\n{cue.text}\n"
        )
    return "\n".join(blocks)


def write_srt(path: str | Path, cues: list[SRTCue]) -> None:
    atomic_write_text(path, serialize_srt(cues))
