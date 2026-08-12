"""Sound-event detection contracts and frame-score aggregation.

The aggregation layer is backend-independent. It refuses to pretend that
amplitude alone is a cough classifier; a real SED adapter must supply labeled
AudioSet/PANNs-like scores.
"""

from __future__ import annotations

import csv
import contextlib
from importlib import metadata as importlib_metadata
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

from .vad import AnalysisDependencyError
from ..utils.paths import sha256_file
from ..utils.intervals import overlap_seconds


TARGET_LABELS = {"cough": "cough", "throat clearing": "throat_clear", "throat_clear": "throat_clear"}


@dataclass(frozen=True)
class SEDFrameScore:
    label: str
    start: float
    end: float
    score: float
    detector: str
    model_version: str

    def __post_init__(self) -> None:
        start = float(self.start)
        end = float(self.end)
        score = float(self.score)
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
            raise ValueError("SED frame timestamps must be finite with start < end.")
        if not math.isfinite(score):
            raise ValueError("SED frame score must be finite.")


@dataclass(frozen=True)
class SoundEvent:
    type: str
    raw_start: float
    raw_end: float
    peak_score: float
    mean_score: float
    detector: str
    model_version: str
    frame_count: int

    @property
    def confidence(self) -> float:
        return self.peak_score

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class SEDAdapter(Protocol):
    def detect(self, audio_path: str | Path) -> tuple[SEDFrameScore, ...]:
        ...


@dataclass(frozen=True)
class DisabledSEDAdapter:
    """Explicitly disabled SED backend for transcript/waveform-only runs."""

    reason: str = "SED disabled by explicit configuration"
    detector: str = "disabled"
    model_version: str = "none"

    def detect(self, audio_path: str | Path) -> tuple[SEDFrameScore, ...]:
        return ()

    def cache_fingerprint(self) -> str:
        return "disabled:v1"


@dataclass
class JSONFrameScoreAdapter:
    """Load explicit frame scores exported by a local SED backend."""

    score_file: str | Path
    detector: str = "json-sed"
    model_version: str = "imported"

    def cache_fingerprint(self) -> str:
        try:
            digest = sha256_file(self.score_file)
        except OSError:
            digest = "missing"
        return f"{self.detector}:{self.model_version}:{digest}"

    def detect(self, audio_path: str | Path) -> tuple[SEDFrameScore, ...]:
        value = json.loads(Path(self.score_file).read_text(encoding="utf-8"))
        raw_scores = value.get("frames", value) if isinstance(value, dict) else value
        if not isinstance(raw_scores, list):
            raise AnalysisDependencyError("SED score JSON must contain a frames list.")
        result = []
        for item in raw_scores:
            if not isinstance(item, dict):
                continue
            try:
                result.append(
                    SEDFrameScore(
                        label=str(item["label"]),
                        start=float(item["start"]),
                        end=float(item["end"]),
                        score=float(item["score"]),
                        detector=str(item.get("detector", self.detector)),
                        model_version=str(item.get("model_version", self.model_version)),
                    )
                )
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise AnalysisDependencyError(f"Invalid SED frame score: {item!r}") from exc
        return tuple(result)


@dataclass
class PannsSEDAdapter:
    """PANNs-compatible adapter boundary.

    The package/model lifecycle differs across PANNs distributions. This class
    performs an explicit availability check and accepts a caller-supplied
    `frame_score_fn`; it never silently substitutes an amplitude heuristic.
    """

    frame_score_fn: object | None = None
    checkpoint_path: str | Path | None = None
    labels_path: str | Path | None = None
    device: str = "cuda"
    sample_rate: int = 32_000
    hop_samples: int = 320
    chunk_seconds: float = 10.0
    chunk_overlap_seconds: float = 1.0
    target_labels: tuple[str, ...] = ("Cough", "Throat clearing")
    detector: str = "panns"
    model_version: str = "runtime"

    def cache_fingerprint(self) -> str:
        checkpoint_path = (
            Path(self.checkpoint_path).expanduser().resolve()
            if self.checkpoint_path
            else _default_panns_checkpoint()
        )
        labels_path = (
            Path(self.labels_path).expanduser().resolve()
            if self.labels_path
            else _default_panns_labels()
        )
        targets = ",".join(self.target_labels)
        runtime_model_version = self.runtime_model_version()
        return (
            f"{self.detector}:adapter-v2:{runtime_model_version}:"
            f"checkpoint={checkpoint_path}:{_asset_digest(checkpoint_path)}:"
            f"labels={labels_path}:{_asset_digest(labels_path)}:"
            f"targets={targets}:device={self.device}:sample_rate={self.sample_rate}:"
            f"hop_samples={self.hop_samples}:chunk={self.chunk_seconds}:overlap={self.chunk_overlap_seconds}:"
            f"callable={bool(callable(self.frame_score_fn))}"
        )

    def runtime_model_version(self) -> str:
        """Return a stable runtime identifier for persisted SED scores.

        ``panns-inference`` imports its label configuration at module import
        time, so package metadata is read without importing the package. A
        caller-provided model version remains authoritative for adapters used
        in tests or by a future compatible backend.
        """

        configured = str(self.model_version).strip()
        if configured and configured.lower() != "runtime":
            return configured
        try:
            package_version = importlib_metadata.version("panns-inference")
        except importlib_metadata.PackageNotFoundError:
            package_version = "unavailable"
        except Exception:
            package_version = "unknown"
        return f"panns-inference-{package_version}"

    def detect(self, audio_path: str | Path) -> tuple[SEDFrameScore, ...]:
        if callable(self.frame_score_fn):
            return self._detect_with_callable(audio_path)
        checkpoint = (
            Path(self.checkpoint_path).expanduser().resolve()
            if self.checkpoint_path
            else _default_panns_checkpoint()
        )
        labels = (
            Path(self.labels_path).expanduser().resolve()
            if self.labels_path
            else _default_panns_labels()
        )
        audio_path = Path(audio_path).expanduser().resolve()
        if not checkpoint.is_file() or checkpoint.stat().st_size < 300_000_000:
            raise AnalysisDependencyError(
                f"PANNs checkpoint is missing or too small: {checkpoint}. "
                "The application will not auto-download model binaries."
            )
        if not labels.is_file():
            raise AnalysisDependencyError(
                f"PANNs AudioSet label CSV is missing: {labels}. Provide it explicitly; no network download is performed."
            )
        # panns-inference's package import reads this conventional path and
        # historically invokes wget when it is absent. Reject a custom path
        # before import so that no import path can trigger that side effect.
        default_labels = _default_panns_labels()
        if labels != default_labels:
            raise AnalysisDependencyError(
                "panns-inference requires AudioSet labels at "
                f"{default_labels}; install the explicit local label asset there."
            )
        if not audio_path.is_file():
            raise AnalysisDependencyError(f"PANNs audio does not exist: {audio_path}")
        label_report = inspect_panns_labels(labels, requested_labels=self.target_labels)
        if not bool(label_report["valid"]):
            detail = str(label_report.get("error") or "required target classes are missing")
            raise AnalysisDependencyError(f"PANNs AudioSet label CSV is invalid: {labels}: {detail}")
        detector = None
        torch_module = None
        try:
            import numpy as np
            import soundfile as sf  # type: ignore[import-not-found]
            import torch as torch_module
            if self.device == "cuda" and not torch_module.cuda.is_available():
                raise AnalysisDependencyError("PANNs is configured for CUDA but torch.cuda is unavailable.")
            if self.device not in {"cuda", "cpu"}:
                raise AnalysisDependencyError(f"Unsupported PANNs device: {self.device}")
            # The package's config module has historical wget side effects when
            # labels are absent; existence was checked above before importing it.
            with contextlib.redirect_stdout(sys.stderr):
                from panns_inference import SoundEventDetection  # type: ignore[import-not-found]
            audio, source_rate = sf.read(str(audio_path), always_2d=False, dtype="float32")
            if getattr(audio, "ndim", 1) > 1:
                audio = audio.mean(axis=1)
            if source_rate != self.sample_rate:
                target_length = max(1, round(len(audio) * self.sample_rate / source_rate))
                source_positions = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
                target_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
                audio = np.interp(target_positions, source_positions, audio).astype("float32")
            # panns-inference prints its constructor diagnostics directly to
            # stdout. Keep the CLI's stdout machine-readable (`--json`) while
            # preserving those diagnostics on stderr for interactive users.
            with contextlib.redirect_stdout(sys.stderr):
                detector = SoundEventDetection(
                    checkpoint_path=str(checkpoint),
                    device=self.device,
                )
            runtime_model_version = self.runtime_model_version()
            target_indexes = _panns_target_indexes(
                getattr(detector, "labels", ()),
                requested_labels=self.target_labels,
            )
            result: list[SEDFrameScore] = []
            duration_seconds = len(audio) / self.sample_rate
            emitted_until_seconds = 0.0
            if self.chunk_seconds <= 0 or self.chunk_overlap_seconds < 0:
                raise AnalysisDependencyError("PANNs chunk duration must be positive and overlap cannot be negative.")
            chunk_samples = max(self.sample_rate, round(self.chunk_seconds * self.sample_rate))
            overlap_samples = max(0, round(self.chunk_overlap_seconds * self.sample_rate))
            if overlap_samples >= chunk_samples:
                raise AnalysisDependencyError("PANNs chunk overlap must be shorter than the chunk duration.")
            stride_samples = chunk_samples - overlap_samples
            for chunk_start in range(0, max(1, len(audio)), stride_samples):
                chunk = audio[chunk_start : chunk_start + chunk_samples]
                if len(chunk) == 0:
                    break
                if len(chunk) < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
                with contextlib.redirect_stdout(sys.stderr):
                    framewise = detector.inference(chunk[None, :])[0]
                offset_seconds = chunk_start / self.sample_rate
                for index, frame in enumerate(framewise):
                    start = offset_seconds + index * self.hop_samples / self.sample_rate
                    if start >= duration_seconds:
                        break
                    end = min(
                        duration_seconds,
                        offset_seconds + (index + 1) * self.hop_samples / self.sample_rate,
                    )
                    # Chunks overlap to give the model context at boundaries,
                    # but the persisted frame stream must remain one frame per
                    # source interval. Keep the first window's score and skip
                    # the duplicate overlap frames from later windows.
                    if start + 1e-9 < emitted_until_seconds:
                        continue
                    for label, label_index in target_indexes.items():
                        result.append(
                            SEDFrameScore(
                                label=label,
                                start=start,
                                end=end,
                                score=float(frame[label_index]),
                                detector=self.detector,
                                model_version=runtime_model_version,
                            )
                        )
                    emitted_until_seconds = max(emitted_until_seconds, end)
            return tuple(result)
        except AnalysisDependencyError:
            raise
        except Exception as exc:
            raise AnalysisDependencyError(f"PANNs SED adapter failed: {type(exc).__name__}: {exc}") from exc
        finally:
            if detector is not None:
                del detector
            if self.device == "cuda" and torch_module is not None:
                try:
                    torch_module.cuda.empty_cache()
                except Exception:
                    pass

    def _detect_with_callable(self, audio_path: str | Path) -> tuple[SEDFrameScore, ...]:
        try:
            raw = self.frame_score_fn(Path(audio_path).resolve())  # type: ignore[misc]
            return tuple(
                SEDFrameScore(
                    label=str(item["label"]),
                    start=float(item["start"]),
                    end=float(item["end"]),
                    score=float(item["score"]),
                    detector=self.detector,
                    model_version=self.model_version,
                )
                for item in raw
            )
        except Exception as exc:
            raise AnalysisDependencyError(f"PANNs SED adapter failed: {type(exc).__name__}: {exc}") from exc


def _default_panns_checkpoint() -> Path:
    return Path.home() / "panns_data" / "Cnn14_DecisionLevelMax_mAP=0.385.pth"


def _default_panns_labels() -> Path:
    return Path.home() / "panns_data" / "class_labels_indices.csv"


def _asset_digest(path: Path) -> str:
    try:
        return sha256_file(path) if path.is_file() else "missing"
    except OSError:
        return "missing"


def inspect_panns_labels(
    path: str | Path,
    *,
    requested_labels: Iterable[str] = ("Cough", "Throat clearing"),
) -> dict[str, object]:
    """Validate a local AudioSet label CSV without importing PANNs.

    ``panns-inference`` has historically imported configuration code with
    download side effects. Keeping this check dependency-free lets diagnostics
    and the adapter reject an incomplete label asset before that import occurs.
    """

    requested = {
        TARGET_LABELS[normalized]
        for label in requested_labels
        if (normalized := str(label).strip().lower()) in TARGET_LABELS
    }
    if not requested:
        return {
            "valid": False,
            "found": {},
            "missing": [],
            "row_count": 0,
            "error": "requested_labels must include a supported AudioSet class",
        }
    label_path = Path(path).expanduser()
    if not label_path.is_file():
        return {
            "valid": False,
            "found": {},
            "missing": sorted(requested),
            "row_count": 0,
            "error": f"file is missing: {label_path}",
        }
    try:
        with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = {str(name).strip() for name in (reader.fieldnames or ()) if name is not None}
            required_columns = {"index", "display_name"}
            missing_columns = sorted(required_columns - fieldnames)
            if missing_columns:
                return {
                    "valid": False,
                    "found": {},
                    "missing": sorted(requested),
                    "row_count": 0,
                    "error": "missing CSV columns: " + ", ".join(missing_columns),
                }
            found: dict[str, int] = {}
            row_count = 0
            for row in reader:
                row_count += 1
                normalized_row = {
                    str(key).strip(): value
                    for key, value in row.items()
                    if key is not None
                }
                display_name = str(normalized_row.get("display_name") or "").strip()
                raw_index = str(normalized_row.get("index") or "").strip()
                if not display_name or not raw_index:
                    return {
                        "valid": False,
                        "found": found,
                        "missing": sorted(requested - set(found)),
                        "row_count": row_count,
                        "error": f"row {row_count + 1} has an empty index or display_name",
                    }
                try:
                    class_index = int(raw_index)
                except ValueError as exc:
                    return {
                        "valid": False,
                        "found": found,
                        "missing": sorted(requested - set(found)),
                        "row_count": row_count,
                        "error": f"row {row_count + 1} has a non-integer index: {raw_index!r}",
                    }
                key = TARGET_LABELS.get(display_name.lower())
                if key in requested:
                    found[key] = class_index
            missing = requested - set(found)
            return {
                "valid": not missing,
                "found": dict(sorted(found.items())),
                "missing": sorted(missing),
                "row_count": row_count,
                "error": (
                    "missing required AudioSet classes: " + ", ".join(sorted(missing))
                    if missing
                    else None
                ),
            }
    except (OSError, UnicodeError, csv.Error) as exc:
        return {
            "valid": False,
            "found": {},
            "missing": sorted(requested),
            "row_count": 0,
            "error": f"could not parse CSV: {type(exc).__name__}: {exc}",
        }


def _panns_target_indexes(
    labels: Iterable[object],
    *,
    requested_labels: Iterable[str] = ("Cough", "Throat clearing"),
) -> dict[str, int]:
    requested = {
        TARGET_LABELS[normalized]
        for label in requested_labels
        if (normalized := str(label).strip().lower()) in TARGET_LABELS
    }
    if not requested:
        raise AnalysisDependencyError("PANNs target_labels must include a supported AudioSet class.")
    result: dict[str, int] = {}
    for index, item in enumerate(labels):
        if isinstance(item, dict):
            display = str(item.get("display_name", item.get("name", "")))
            class_index = int(item.get("index", index))
        else:
            display = str(item)
            class_index = index
        key = TARGET_LABELS.get(display.strip().lower())
        if key:
            result[key] = class_index
    missing = requested - set(result)
    if missing:
        raise AnalysisDependencyError(
            "PANNs label map is missing required AudioSet classes: " + ", ".join(sorted(missing))
        )
    return result


def aggregate_sed_events(
    frames: Iterable[SEDFrameScore],
    *,
    candidate_threshold: float = 0.20,
    merge_gap_seconds: float = 0.20,
    protected_intervals: Iterable[Sequence[float]] = (),
) -> tuple[SoundEvent, ...]:
    """Join above-threshold frames without crossing protected speech."""

    protected = tuple(
        (float(item[0]), float(item[1]))
        for item in protected_intervals
        if len(item) == 2 and float(item[0]) < float(item[1])
    )
    grouped: dict[str, list[SEDFrameScore]] = {}
    for frame in frames:
        key = TARGET_LABELS.get(frame.label.strip().lower())
        if key is None or frame.score < candidate_threshold or frame.end <= frame.start:
            continue
        grouped.setdefault(key, []).append(frame)
    events: list[SoundEvent] = []
    for event_type, values in grouped.items():
        values.sort(key=lambda item: item.start)
        current: list[SEDFrameScore] = []
        for frame in values:
            bridge = (current[-1].end, frame.start) if current else (0.0, 0.0)
            crosses_protected = bool(
                current
                and any(
                    overlap_seconds(bridge, item) > 0.0
                    or (bridge[0] <= item[0] and item[1] <= bridge[1])
                    for item in protected
                )
            )
            if current and (frame.start - current[-1].end > merge_gap_seconds or crosses_protected):
                events.append(_event_from_frames(event_type, current))
                current = []
            current.append(frame)
        if current:
            events.append(_event_from_frames(event_type, current))
    return tuple(sorted(events, key=lambda item: (item.raw_start, item.raw_end, item.type)))


def _event_from_frames(event_type: str, frames: list[SEDFrameScore]) -> SoundEvent:
    return SoundEvent(
        type=event_type,
        raw_start=min(frame.start for frame in frames),
        raw_end=max(frame.end for frame in frames),
        peak_score=max(frame.score for frame in frames),
        mean_score=sum(frame.score for frame in frames) / len(frames),
        detector=frames[0].detector,
        model_version=frames[0].model_version,
        frame_count=len(frames),
    )
