"""Explicit VFR handling plans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .ffmpeg import build_cfr_preview_command
from .probe import MediaProbe, parse_rate


@dataclass(frozen=True)
class VFRPlan:
    source_path: str
    classification: str
    target_fps: float | None
    requires_preview_proxy: bool
    requires_cfr_render: bool
    command: tuple[str, ...] | None


def target_fps_for_probe(probe: MediaProbe) -> float | None:
    return probe.frame_rate.average_fps or probe.frame_rate.nominal_fps


def build_vfr_plan(
    probe: MediaProbe,
    preview_output: str | Path,
    *,
    preview_codec: str = "h264_nvenc",
    create_preview_proxy: bool = True,
    render_to_cfr: bool = True,
) -> VFRPlan:
    target_fps = target_fps_for_probe(probe)
    classification = str(probe.frame_rate.classification).upper()
    # UNKNOWN is not permission to assume CFR.  If metadata/timestamp probing
    # was incomplete, keep the same explicit safety path as VFR whenever a
    # caller asks for a proxy or CFR render.
    needs_frame_rate_safety = classification in {"VFR", "UNKNOWN"}
    requires_proxy = bool(needs_frame_rate_safety and create_preview_proxy)
    requires_render = bool(needs_frame_rate_safety and render_to_cfr)
    command = None
    if requires_proxy and target_fps:
        command = build_cfr_preview_command(
            probe.source_path,
            preview_output,
            fps=target_fps,
            codec=preview_codec,
        )
    return VFRPlan(
        source_path=probe.source_path,
        classification=classification,
        target_fps=target_fps,
        requires_preview_proxy=requires_proxy,
        requires_cfr_render=requires_render,
        command=command,
    )
