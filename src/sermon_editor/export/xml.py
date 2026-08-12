"""Open FCP XML timeline export for NLE handoff."""

from __future__ import annotations

import os
import math
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from ..project.timeline import TimestampMap
from ..utils.paths import atomic_write_text


@dataclass(frozen=True)
class FrameRate:
    timebase: int
    ntsc: bool


def frame_rate_from_fps(fps: float) -> FrameRate:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    common = {
        23.976: FrameRate(24, True),
        29.97: FrameRate(30, True),
        59.94: FrameRate(60, True),
    }
    for value, rate in common.items():
        if abs(fps - value) < 0.01:
            return rate
    rounded = round(fps)
    if abs(fps - rounded) > 0.001:
        raise ValueError(
            f"Unsupported non-integer XML frame rate {fps:g}; provide a standard integer or 23.976/29.97/59.94 fps."
        )
    return FrameRate(rounded, False)


def _frames(seconds: float, rate: FrameRate) -> int:
    # FCP XML represents 23.976/29.97/59.94 as a timebase plus ``ntsc=TRUE``.
    # The timebase is the nominal integer, not the actual number of frames per
    # second.  Using the nominal value would accumulate drift on longer clips.
    frames_per_second = rate.timebase * (1000.0 / 1001.0 if rate.ntsc else 1.0)
    return round(seconds * frames_per_second)


def _path_url(path: str | Path) -> str:
    value = str(Path(path).resolve()).replace("\\", "/")
    if len(value) >= 2 and value[1] == ":":
        value = "/" + value
    return "file://" + urllib.parse.quote(value, safe="/:@")


def build_fcp_xml(
    *,
    source_path: str | Path,
    source_duration_seconds: float,
    timestamp_map: TimestampMap,
    fps: float,
    width: int,
    height: int,
    sequence_name: str = "Sermon Auto Editor Timeline",
) -> str:
    rate = frame_rate_from_fps(fps)
    root = ET.Element("xmeml", {"version": "5"})
    sequence = ET.SubElement(root, "sequence", {"id": "sequence-1"})
    ET.SubElement(sequence, "name").text = sequence_name
    ET.SubElement(sequence, "duration").text = str(_frames(timestamp_map.edited_duration, rate))
    rate_node = ET.SubElement(sequence, "rate")
    ET.SubElement(rate_node, "timebase").text = str(rate.timebase)
    ET.SubElement(rate_node, "ntsc").text = "TRUE" if rate.ntsc else "FALSE"
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    format_node = ET.SubElement(video, "format")
    sample = ET.SubElement(format_node, "samplecharacteristics")
    ET.SubElement(sample, "width").text = str(width)
    ET.SubElement(sample, "height").text = str(height)
    sample_rate = ET.SubElement(sample, "rate")
    ET.SubElement(sample_rate, "timebase").text = str(rate.timebase)
    ET.SubElement(sample_rate, "ntsc").text = "TRUE" if rate.ntsc else "FALSE"
    track = ET.SubElement(video, "track")
    audio = ET.SubElement(media, "audio")
    audio_track = ET.SubElement(audio, "track")
    source_file = ET.Element("file", {"id": "file-1"})
    ET.SubElement(source_file, "name").text = Path(source_path).name
    ET.SubElement(source_file, "pathurl").text = _path_url(source_path)
    ET.SubElement(source_file, "duration").text = str(_frames(source_duration_seconds, rate))
    file_rate = ET.SubElement(source_file, "rate")
    ET.SubElement(file_rate, "timebase").text = str(rate.timebase)
    ET.SubElement(file_rate, "ntsc").text = "TRUE" if rate.ntsc else "FALSE"
    if not timestamp_map.clips:
        raise ValueError("Cannot export an XML timeline without at least one KEEP clip.")
    edited_frame_cursor = 0
    for index, clip in enumerate(timestamp_map.clips):
        source_start_frame = _frames(clip.source_start, rate)
        source_end_frame = _frames(clip.source_end, rate)
        clip_frame_count = source_end_frame - source_start_frame
        if clip_frame_count <= 0:
            raise ValueError(
                "A KEEP clip is shorter than one frame at the selected XML frame rate."
            )
        clip_node = ET.SubElement(track, "clipitem", {"id": f"video-clip-{index + 1}"})
        _write_clip_fields(
            clip_node,
            clip,
            rate,
            source_file,
            prefix="video",
            source_start_frame=source_start_frame,
            source_end_frame=source_end_frame,
            edited_start_frame=edited_frame_cursor,
        )
        audio_clip = ET.SubElement(audio_track, "clipitem", {"id": f"audio-clip-{index + 1}"})
        _write_clip_fields(
            audio_clip,
            clip,
            rate,
            source_file,
            prefix="audio",
            source_start_frame=source_start_frame,
            source_end_frame=source_end_frame,
            edited_start_frame=edited_frame_cursor,
        )
        clip_ids = (f"video-clip-{index + 1}", f"audio-clip-{index + 1}")
        _append_link(clip_node, clip_ids[0], "video", 1, index + 1)
        _append_link(clip_node, clip_ids[1], "audio", 1, index + 1)
        _append_link(audio_clip, clip_ids[0], "video", 1, index + 1)
        _append_link(audio_clip, clip_ids[1], "audio", 1, index + 1)
        edited_frame_cursor += clip_frame_count
    # Copy a file element into each track so the XML remains self-contained.
    for clip_node in list(track) + list(audio_track):
        clip_node.append(ET.fromstring(ET.tostring(source_file, encoding="unicode")))
    ET.SubElement(sequence, "ismasterclip").text = "FALSE"
    # Encode as UTF-8 explicitly. ``encoding="unicode"`` can emit an
    # ``us-ascii`` declaration while retaining non-ASCII Korean names, which
    # makes the handoff file self-contradictory for some NLE importers.
    sequence.find("duration").text = str(edited_frame_cursor)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode("utf-8")


def _write_clip_fields(
    node: ET.Element,
    clip,
    rate: FrameRate,
    source_file: ET.Element,
    *,
    prefix: str,
    source_start_frame: int,
    source_end_frame: int,
    edited_start_frame: int,
) -> None:
    clip_frame_count = source_end_frame - source_start_frame
    ET.SubElement(node, "name").text = Path(source_file.findtext("name", "source")).stem
    ET.SubElement(node, "duration").text = str(clip_frame_count)
    clip_rate = ET.SubElement(node, "rate")
    ET.SubElement(clip_rate, "timebase").text = str(rate.timebase)
    ET.SubElement(clip_rate, "ntsc").text = "TRUE" if rate.ntsc else "FALSE"
    ET.SubElement(node, "start").text = str(edited_start_frame)
    ET.SubElement(node, "end").text = str(edited_start_frame + clip_frame_count)
    ET.SubElement(node, "in").text = str(source_start_frame)
    ET.SubElement(node, "out").text = str(source_end_frame)
    ET.SubElement(node, "enabled").text = "TRUE"
    ET.SubElement(node, "mediatype").text = prefix
    if prefix == "audio":
        source_track = ET.SubElement(node, "sourcetrack")
        ET.SubElement(source_track, "mediatype").text = "audio"
        ET.SubElement(source_track, "trackindex").text = "1"


def _append_link(node: ET.Element, clip_ref: str, media_type: str, track_index: int, clip_index: int) -> None:
    link = ET.SubElement(node, "link")
    ET.SubElement(link, "linkclipref").text = clip_ref
    ET.SubElement(link, "mediatype").text = media_type
    ET.SubElement(link, "trackindex").text = str(track_index)
    ET.SubElement(link, "clipindex").text = str(clip_index)


def write_fcp_xml(path: str | Path, **kwargs) -> None:
    output_path = Path(path).resolve()
    source_path = Path(kwargs.get("source_path", "")).resolve()
    same_file = output_path == source_path
    if not same_file and output_path.is_file() and source_path.is_file():
        try:
            same_file = os.path.samefile(output_path, source_path)
        except OSError as exc:
            raise ValueError(
                "Could not verify that the XML output is distinct from the source video."
            ) from exc
    if same_file:
        raise ValueError("Refusing to write XML over the source video.")
    atomic_write_text(output_path, build_fcp_xml(**kwargs) + "\n")
