"""PCM waveform cache and speech-safe acoustic boundary refinement."""

from __future__ import annotations

import json
import math
import struct
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from ..utils.intervals import Interval, intersects, overlap_seconds, union_intervals, valid_interval
from ..utils.paths import atomic_write_text, sha256_file


class WaveformError(RuntimeError):
    """Raised when waveform input or a requested refinement is invalid."""


DEFAULT_BOUNDARY_QUIET_ENERGY = 0.04


@dataclass(frozen=True)
class WaveformFeatures:
    source_audio: str
    source_sha256: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_count: int
    hop_seconds: float
    rms: tuple[float, ...]
    peak: tuple[float, ...]
    duration_seconds: float
    format_version: int = 1

    def __post_init__(self) -> None:
        if not self.source_audio or not self.source_sha256:
            raise WaveformError("Waveform cache is missing its source identity.")
        if self.sample_rate < 1 or self.channels < 1 or self.sample_width_bytes != 2:
            raise WaveformError("Waveform cache contains invalid PCM metadata.")
        if self.frame_count < 0 or not math.isfinite(self.hop_seconds) or self.hop_seconds < 0.005:
            raise WaveformError("Waveform cache contains invalid frame or hop metadata.")
        if not math.isfinite(self.duration_seconds) or self.duration_seconds < 0:
            raise WaveformError("Waveform cache contains an invalid duration.")
        frames_per_hop = max(1, int(round(self.sample_rate * self.hop_seconds)))
        expected_feature_count = (
            0 if self.frame_count == 0 else math.ceil(self.frame_count / frames_per_hop)
        )
        if len(self.rms) != expected_feature_count:
            raise WaveformError(
                "Waveform cache feature count does not match frame_count and hop metadata."
            )
        expected_duration = self.frame_count / self.sample_rate
        if abs(self.duration_seconds - expected_duration) > max(1e-6, self.hop_seconds):
            raise WaveformError("Waveform cache duration does not match PCM frame metadata.")
        if len(self.rms) != len(self.peak):
            raise WaveformError("Waveform cache RMS and peak arrays have different lengths.")
        if any(
            not math.isfinite(value) or value < 0
            for value in (*self.rms, *self.peak)
        ):
            raise WaveformError("Waveform cache contains a non-finite or negative feature value.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "WaveformFeatures":
        return cls(
            source_audio=str(value["source_audio"]),
            source_sha256=str(value["source_sha256"]),
            sample_rate=int(value["sample_rate"]),
            channels=int(value["channels"]),
            sample_width_bytes=int(value["sample_width_bytes"]),
            frame_count=int(value["frame_count"]),
            hop_seconds=float(value["hop_seconds"]),
            rms=tuple(float(item) for item in value.get("rms", [])),
            peak=tuple(float(item) for item in value.get("peak", [])),
            duration_seconds=float(value["duration_seconds"]),
            format_version=int(value.get("format_version", 1)),
        )

    def save(self, path: str | Path) -> None:
        atomic_write_text(path, json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "WaveformFeatures":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise WaveformError("Waveform cache root must be an object.")
        return cls.from_dict(value)

    def time_at(self, index: int) -> float:
        return index * self.hop_seconds

    def index_at(self, seconds: float) -> int:
        if not self.rms:
            return 0
        return max(0, min(len(self.rms) - 1, int(round(seconds / self.hop_seconds))))

    def energy_at(self, seconds: float) -> float:
        return self.rms[self.index_at(seconds)] if self.rms else 0.0


def _pcm16_rms_peak(raw: bytes, channels: int) -> tuple[float, float]:
    if not raw:
        return 0.0, 0.0
    if len(raw) % 2:
        raw = raw[:-1]
    values = struct.unpack("<" + "h" * (len(raw) // 2), raw)
    if channels > 1:
        values = values[: len(values) - (len(values) % channels)]
        mono = [sum(values[index : index + channels]) / channels for index in range(0, len(values), channels)]
    else:
        mono = list(values)
    if not mono:
        return 0.0, 0.0
    scale = 32768.0
    squares = sum((sample / scale) ** 2 for sample in mono)
    return math.sqrt(squares / len(mono)), max(abs(sample) for sample in mono) / scale


def build_waveform_features(
    audio_path: str | Path,
    *,
    hop_seconds: float = 0.010,
) -> WaveformFeatures:
    """Build a 5-10ms-compatible feature grid from project PCM audio."""

    path = Path(audio_path).resolve()
    if not path.is_file():
        raise WaveformError(f"Analysis audio does not exist: {path}")
    if not math.isfinite(hop_seconds) or hop_seconds < 0.005:
        raise WaveformError("hop_seconds must be positive")
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        if sample_width != 2:
            raise WaveformError(
                f"Only PCM 16-bit analysis audio is supported, received sample width {sample_width}."
            )
        if channels < 1 or sample_rate <= 0:
            raise WaveformError("WAV metadata is invalid.")
        frames_per_hop = max(1, int(round(sample_rate * hop_seconds)))
        rms: list[float] = []
        peak: list[float] = []
        while True:
            raw = handle.readframes(frames_per_hop)
            if not raw:
                break
            current_rms, current_peak = _pcm16_rms_peak(raw, channels)
            rms.append(current_rms)
            peak.append(current_peak)
    duration = frame_count / sample_rate
    return WaveformFeatures(
        source_audio=str(path),
        source_sha256=sha256_file(path),
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frame_count=frame_count,
        hop_seconds=frames_per_hop / sample_rate,
        rms=tuple(rms),
        peak=tuple(peak),
        duration_seconds=duration,
    )


def build_and_save_waveform_cache(
    audio_path: str | Path,
    cache_path: str | Path,
    *,
    hop_seconds: float = 0.010,
) -> WaveformFeatures:
    features = build_waveform_features(audio_path, hop_seconds=hop_seconds)
    features.save(cache_path)
    return features


def low_energy_intervals(
    features: WaveformFeatures,
    *,
    threshold: float = 0.02,
    minimum_seconds: float = 0.0,
) -> list[Interval]:
    """Return contiguous low-energy regions from the cached grid."""

    if not math.isfinite(threshold) or threshold < 0:
        raise WaveformError("threshold cannot be negative")
    results: list[Interval] = []
    start_index: int | None = None
    for index, value in enumerate(features.rms):
        is_quiet = value <= threshold
        if is_quiet and start_index is None:
            start_index = index
        if (not is_quiet or index == len(features.rms) - 1) and start_index is not None:
            start = features.time_at(start_index)
            end = min(
                features.duration_seconds,
                (index + 1) * features.hop_seconds if is_quiet and index == len(features.rms) - 1 else index * features.hop_seconds,
            )
            if end > start and end - start >= minimum_seconds:
                results.append((start, end))
            start_index = None
    return results


@dataclass(frozen=True)
class BoundaryRefinement:
    raw_start: float
    raw_end: float
    proposed_start: float | None
    proposed_end: float | None
    refined_start: float | None
    refined_end: float | None
    status: str
    confidence: float
    left_energy: float | None
    right_energy: float | None
    protected_overlap_seconds: float
    padding_shrunk: bool = False
    reason: str | None = None
    left_score: float | None = None
    right_score: float | None = None
    quiet_margin_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status == "PASS"

    @property
    def interval(self) -> Interval | None:
        if self.refined_start is None or self.refined_end is None:
            return None
        return self.refined_start, self.refined_end


def _boundary_candidates(
    features: WaveformFeatures,
    target: float,
    *,
    radius: float,
    prefer_before: bool,
    quiet_energy_threshold: float = DEFAULT_BOUNDARY_QUIET_ENERGY,
    require_quiet: bool = True,
) -> list[tuple[float, float, float]]:
    if not features.rms:
        return []
    if quiet_energy_threshold < 0:
        raise WaveformError("quiet_energy_threshold cannot be negative")
    minimum = max(0.0, target - radius)
    maximum = min(features.duration_seconds, target + radius)
    first = max(0, int(math.floor(minimum / features.hop_seconds)))
    last = min(len(features.rms) - 1, int(math.ceil(maximum / features.hop_seconds)))
    candidates: list[tuple[float, float, float]] = []
    for index in range(first, last + 1):
        position = features.time_at(index)
        if position < minimum - features.hop_seconds or position > maximum + features.hop_seconds:
            continue
        # A left boundary must not move into the candidate, and a right
        # boundary must not move backwards into it.  This prevents a low
        # energy frame *inside* a rough event from becoming a falsely neat
        # but incomplete cut.
        if prefer_before and position > target + features.hop_seconds * 0.51:
            continue
        if not prefer_before and position < target - features.hop_seconds * 0.51:
            continue
        if require_quiet and features.rms[index] > quiet_energy_threshold:
            continue
        neighbor_start = max(0, index - 1)
        neighbor_end = min(len(features.rms), index + 2)
        neighborhood = features.rms[neighbor_start:neighbor_end]
        stability = sum(neighborhood) / max(1, len(neighborhood))
        variation = max(neighborhood) - min(neighborhood) if neighborhood else 0.0
        quiet_left = index
        while quiet_left > 0 and features.rms[quiet_left - 1] <= quiet_energy_threshold:
            quiet_left -= 1
        quiet_right = index + 1
        while quiet_right < len(features.rms) and features.rms[quiet_right] <= quiet_energy_threshold:
            quiet_right += 1
        quiet_margin = max(0.0, (quiet_right - quiet_left) * features.hop_seconds)
        distance = abs(position - target) / max(radius, features.hop_seconds)
        directional_penalty = 0.0
        if prefer_before and position > target:
            directional_penalty = 0.10
        if not prefer_before and position < target:
            directional_penalty = 0.10
        # Lower is safer.  The score is intentionally composed from exposed
        # acoustic signals rather than an opaque classifier: local energy,
        # continuity/variation, distance to the model edge, and quiet margin.
        score = (
            stability
            + 0.10 * variation
            + 0.08 * distance
            + directional_penalty
            - min(0.05, quiet_margin / max(radius, features.hop_seconds) * 0.05)
        )
        candidates.append((score, position, quiet_margin))
    # File edges are valid physical boundaries even when the edge frame is
    # energetic. Keep them as a lower-priority option so a cough at the very
    # beginning/end can still be represented without inventing samples beyond
    # the file. Interior boundaries still require a genuinely quiet frame.
    if prefer_before and target <= features.hop_seconds * 0.51:
        edge_energy = features.rms[0]
        edge_distance = abs(target) / max(radius, features.hop_seconds)
        candidates.append((0.20 + edge_energy + 0.08 * edge_distance, 0.0, 0.0))
    if not prefer_before and target >= features.duration_seconds - features.hop_seconds * 0.51:
        edge_index = len(features.rms) - 1
        edge_energy = features.rms[edge_index]
        edge_distance = abs(features.duration_seconds - target) / max(radius, features.hop_seconds)
        candidates.append(
            (
                0.20 + edge_energy + 0.08 * edge_distance,
                features.duration_seconds,
                0.0,
            )
        )
    return sorted(candidates, key=lambda value: value[0])


def _safe_padding(
    start: float,
    end: float,
    *,
    pre_padding: float,
    post_padding: float,
    protected: Sequence[Sequence[float]],
    duration: float,
) -> tuple[float, float, bool] | None:
    proposed_start = max(0.0, start - max(0.0, pre_padding))
    proposed_end = min(duration, end + max(0.0, post_padding))
    shrunk = False
    for protected_start, protected_end in protected:
        if protected_end <= proposed_start or protected_start >= start:
            continue
        if protected_start < start and protected_end > proposed_start:
            proposed_start = max(proposed_start, protected_end)
            shrunk = True
    for protected_start, protected_end in protected:
        if protected_start >= end and protected_start < proposed_end:
            proposed_end = min(proposed_end, protected_start)
            shrunk = True
    if proposed_end <= proposed_start or intersects((proposed_start, proposed_end), protected):
        return None
    return proposed_start, proposed_end, shrunk


def refine_boundaries(
    features: WaveformFeatures,
    raw_start: float,
    raw_end: float,
    *,
    protected_intervals: Iterable[Sequence[float]] = (),
    search_radius_seconds: float = 0.250,
    pre_padding_seconds: float = 0.080,
    post_padding_seconds: float = 0.120,
    quiet_energy_threshold: float = DEFAULT_BOUNDARY_QUIET_ENERGY,
    allow_protected_overlap: bool = False,
    require_quiet: bool = True,
) -> BoundaryRefinement:
    """Snap a rough event to low-energy boundaries without entering speech."""

    protected = union_intervals(
        tuple(map(float, item))
        for item in protected_intervals
        if valid_interval(item)
    )
    if not valid_interval((raw_start, raw_end)) or raw_end > features.duration_seconds + 1e-9:
        return BoundaryRefinement(
            raw_start,
            raw_end,
            None,
            None,
            None,
            None,
            "INVALID_RANGE",
            0.0,
            None,
            None,
            sum(overlap_seconds((raw_start, raw_end), item) for item in protected),
            reason="Candidate timestamps are invalid or outside the audio duration.",
        )
    raw_overlap = sum(overlap_seconds((raw_start, raw_end), item) for item in protected)
    if raw_overlap > 0 and not allow_protected_overlap:
        return BoundaryRefinement(
            raw_start,
            raw_end,
            None,
            None,
            None,
            None,
            "RAW_SPEECH_OVERLAP",
            0.0,
            None,
            None,
            raw_overlap,
            reason="The raw event intersects protected speech; no boundary may promote it.",
        )

    search_protected = [] if allow_protected_overlap else protected
    left_candidates = _boundary_candidates(
        features,
        raw_start,
        radius=search_radius_seconds,
        prefer_before=True,
        quiet_energy_threshold=quiet_energy_threshold,
        require_quiet=require_quiet,
    )
    right_candidates = _boundary_candidates(
        features,
        raw_end,
        radius=search_radius_seconds,
        prefer_before=False,
        quiet_energy_threshold=quiet_energy_threshold,
        require_quiet=require_quiet,
    )
    if not left_candidates or not right_candidates:
        return BoundaryRefinement(
            raw_start,
            raw_end,
            None,
            None,
            None,
            None,
            "REFINEMENT_FAILED",
            0.0,
            None,
            None,
            0.0,
            reason="No waveform samples were available in the bounded search area.",
        )

    chosen: tuple[float, float, float, float, float, float] | None = None
    for left_score, left, left_margin in left_candidates:
        for right_score, right, right_margin in right_candidates:
            if right <= left:
                continue
            interval = (left, right)
            if intersects(interval, search_protected):
                continue
            chosen = (
                left,
                right,
                left_score,
                right_score,
                left_margin,
                right_margin,
            )
            break
        if chosen:
            break
    if chosen is None:
        return BoundaryRefinement(
            raw_start,
            raw_end,
            None,
            None,
            None,
            None,
            "REFINEMENT_FAILED",
            raw_overlap,
            None,
            None,
            0.0,
            reason="Every bounded boundary pair intersected protected speech or was invalid.",
        )

    refined_start, refined_end, left_score, right_score, left_margin, right_margin = chosen
    requested_start = max(0.0, refined_start - pre_padding_seconds)
    requested_end = min(features.duration_seconds, refined_end + post_padding_seconds)
    requested_overlap = sum(overlap_seconds((requested_start, requested_end), item) for item in protected)
    padded = _safe_padding(
        refined_start,
        refined_end,
        pre_padding=pre_padding_seconds,
        post_padding=post_padding_seconds,
        protected=search_protected,
        duration=features.duration_seconds,
    )
    if padded is None:
        return BoundaryRefinement(
            raw_start,
            raw_end,
            None,
            None,
            refined_start,
            refined_end,
            "REFINED_SPEECH_OVERLAP",
            0.0,
            features.energy_at(refined_start),
            features.energy_at(refined_end),
            requested_overlap,
            reason="Requested padding could not be kept outside protected speech.",
            left_score=left_score,
            right_score=right_score,
            quiet_margin_seconds=min(left_margin, right_margin),
        )
    padded_start, padded_end, shrunk = padded
    confidence = max(0.0, min(1.0, 1.0 - ((left_score + right_score) / 2.0)))
    padded_overlap = sum(overlap_seconds((padded_start, padded_end), item) for item in protected)
    status = "RAW_SPEECH_OVERLAP" if raw_overlap > 0 else "PASS"
    reason = (
        "Waveform boundaries retained for explicit human review despite protected-speech overlap."
        if raw_overlap > 0
        else "Waveform boundaries selected within the bounded search radius."
    )
    return BoundaryRefinement(
        raw_start,
        raw_end,
        requested_start,
        requested_end,
        padded_start,
        padded_end,
        status,
        confidence,
        features.energy_at(refined_start),
        features.energy_at(refined_end),
        padded_overlap,
        padding_shrunk=shrunk,
        reason=reason,
        left_score=left_score,
        right_score=right_score,
        quiet_margin_seconds=min(left_margin, right_margin),
    )
