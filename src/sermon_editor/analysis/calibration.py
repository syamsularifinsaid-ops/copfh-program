"""Offline calibration metrics for a user-owned validation manifest."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..utils.intervals import Interval, overlap_seconds, union_intervals, valid_interval


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    predicted_events: tuple[Interval, ...]
    reference_events: tuple[Interval, ...]
    protected_speech: tuple[Interval, ...]
    analysis_realtime_factor: float | None = None
    render_realtime_factor: float | None = None


@dataclass(frozen=True)
class CalibrationResult:
    cases: int
    predicted_events: int
    reference_events: int
    true_positive_events: int
    false_positive_events: int
    missed_events: int
    precision: float
    recall: float
    mean_boundary_error_seconds: float | None
    false_auto_cut_count: int
    false_auto_cut_overlap_seconds: float
    damaged_speech_events: int
    damaged_speech_seconds: float
    false_speech_deletion_free: bool
    mean_analysis_realtime_factor: float | None
    mean_render_realtime_factor: float | None
    case_results: tuple[dict[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_manifest(path: str | Path) -> tuple[CalibrationCase, ...]:
    """Load a JSON manifest containing project timelines or explicit intervals.

    Each case may provide either `predicted_events` directly or a `.sermonedit`
    `project` path. Reference event and protected-speech intervals are always
    supplied by the evaluator so the metric remains independent of a model.
    """

    manifest_path = Path(path).resolve()
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_cases = value.get("cases", []) if isinstance(value, dict) else value
    if not isinstance(raw_cases, list):
        raise ValueError("Calibration manifest must contain a cases list.")
    if not raw_cases:
        raise ValueError("Calibration manifest must contain at least one labeled case.")
    result: list[CalibrationCase] = []
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid calibration case at index {index}.")
        if "reference_events" not in raw or "protected_speech" not in raw:
            raise ValueError(
                f"Calibration case {index + 1} must explicitly provide reference_events and protected_speech."
            )
        predicted = raw.get("predicted_events")
        project_value = raw.get("project")
        project: Path | None = None
        if project_value is not None:
            project_text = str(project_value).strip()
            if not project_text:
                raise ValueError(f"Calibration case {index + 1} has an empty project path.")
            project = Path(project_text)
            if not project.is_absolute():
                project = manifest_path.parent / project
            project = project.resolve()
            if not project.is_dir():
                raise ValueError(
                    f"Calibration case {index + 1} project directory does not exist: {project}"
                )
        if predicted is None:
            if project is None:
                raise ValueError(
                    f"Calibration case {index + 1} must provide predicted_events or project."
                )
            predicted = _timeline_auto_cuts(project)
        project_metrics = _project_timing_metrics(project) if project else {}
        result.append(
            CalibrationCase(
                name=str(raw.get("name", f"case-{index + 1}")),
                predicted_events=_intervals(predicted or (), "predicted_events"),
                reference_events=_intervals(raw["reference_events"], "reference_events"),
                protected_speech=_intervals(raw["protected_speech"], "protected_speech"),
                analysis_realtime_factor=_optional_metric(
                    raw.get("analysis_realtime_factor", project_metrics.get("analysis_realtime_factor")),
                    "analysis_realtime_factor",
                ),
                render_realtime_factor=_optional_metric(
                    raw.get("render_realtime_factor", project_metrics.get("render_realtime_factor")),
                    "render_realtime_factor",
                ),
            )
        )
    return tuple(result)


def evaluate_manifest(cases: Iterable[CalibrationCase], *, match_tolerance_seconds: float = 0.25) -> CalibrationResult:
    try:
        match_tolerance_seconds = float(match_tolerance_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("match_tolerance_seconds must be a finite non-negative number.") from exc
    if not math.isfinite(match_tolerance_seconds) or match_tolerance_seconds < 0:
        raise ValueError("match_tolerance_seconds must be a finite non-negative number.")
    case_results: list[dict[str, object]] = []
    true_positive = false_positive = missed = 0
    boundary_errors: list[float] = []
    false_speech_overlap = 0.0
    false_auto_cut_count = 0
    damaged_speech_events = 0
    analysis_factors: list[float] = []
    render_factors: list[float] = []
    case_values = tuple(cases)
    if not case_values:
        raise ValueError("Calibration requires at least one labeled case.")
    for case in case_values:
        matched_reference: set[int] = set()
        case_tp = 0
        case_boundary_errors: list[float] = []
        for predicted in case.predicted_events:
            match_index = next(
                (
                    index
                    for index, reference in enumerate(case.reference_events)
                    if index not in matched_reference
                    and _intervals_match(predicted, reference, match_tolerance_seconds)
                ),
                None,
            )
            if match_index is None:
                false_positive += 1
                continue
            matched_reference.add(match_index)
            true_positive += 1
            case_tp += 1
            reference = case.reference_events[match_index]
            error = (abs(predicted[0] - reference[0]) + abs(predicted[1] - reference[1])) / 2.0
            boundary_errors.append(error)
            case_boundary_errors.append(error)
        case_missed = len(case.reference_events) - len(matched_reference)
        missed += case_missed
        protected_union = union_intervals(case.protected_speech)
        case_overlaps = [
            sum(overlap_seconds(predicted, protected) for protected in protected_union)
            for predicted in case.predicted_events
        ]
        case_damaged_events = sum(overlap > 1e-9 for overlap in case_overlaps)
        case_overlap = sum(case_overlaps)
        false_auto_cut_count += case_damaged_events
        damaged_speech_events += case_damaged_events
        false_speech_overlap += case_overlap
        if case.analysis_realtime_factor is not None:
            analysis_factors.append(case.analysis_realtime_factor)
        if case.render_realtime_factor is not None:
            render_factors.append(case.render_realtime_factor)
        case_results.append(
            {
                "name": case.name,
                "predicted_events": len(case.predicted_events),
                "reference_events": len(case.reference_events),
                "true_positive_events": case_tp,
                "false_positive_events": len(case.predicted_events) - case_tp,
                "missed_events": case_missed,
                "mean_boundary_error_seconds": (
                    sum(case_boundary_errors) / len(case_boundary_errors) if case_boundary_errors else None
                ),
                "false_auto_cut_count": case_damaged_events,
                "false_auto_cut_overlap_seconds": case_overlap,
                "damaged_speech_events": case_damaged_events,
                "damaged_speech_seconds": case_overlap,
                "analysis_realtime_factor": case.analysis_realtime_factor,
                "render_realtime_factor": case.render_realtime_factor,
            }
        )
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + missed) if true_positive + missed else 0.0
    return CalibrationResult(
        cases=len(case_values),
        predicted_events=true_positive + false_positive,
        reference_events=true_positive + missed,
        true_positive_events=true_positive,
        false_positive_events=false_positive,
        missed_events=missed,
        precision=precision,
        recall=recall,
        mean_boundary_error_seconds=sum(boundary_errors) / len(boundary_errors) if boundary_errors else None,
        false_auto_cut_count=false_auto_cut_count,
        false_auto_cut_overlap_seconds=false_speech_overlap,
        damaged_speech_events=damaged_speech_events,
        damaged_speech_seconds=false_speech_overlap,
        false_speech_deletion_free=(false_auto_cut_count == 0 and false_speech_overlap <= 1e-9),
        mean_analysis_realtime_factor=(sum(analysis_factors) / len(analysis_factors) if analysis_factors else None),
        mean_render_realtime_factor=(sum(render_factors) / len(render_factors) if render_factors else None),
        case_results=tuple(case_results),
    )


def _intervals(value: object, field_name: str) -> tuple[Interval, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of [start, end] intervals.")
    result: list[Interval] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid interval in {field_name}: {item!r}")
        try:
            interval = (float(item[0]), float(item[1]))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid interval in {field_name}: {item!r}") from exc
        if not valid_interval(interval):
            raise ValueError(f"Invalid interval in {field_name}: {item!r}")
        result.append(interval)
    return tuple(result)


def _timeline_auto_cuts(project: Path) -> list[Interval]:
    project = project.resolve()
    if not project.is_dir():
        raise ValueError(f"Calibration project directory does not exist: {project}")
    path = project / "analysis" / "timeline.json"
    if not path.is_file():
        raise ValueError(f"Calibration project has no analysis/timeline.json: {project}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Calibration timeline is not readable JSON: {path}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("events", []), list):
        raise ValueError(f"Calibration timeline has no events list: {path}")
    raw_events = value.get("events", []) if isinstance(value, dict) else []
    result = []
    for raw in raw_events:
        # Calibration's primary safety metric is automatic deletion only;
        # deliberately approved REVIEW events are manual overrides and must
        # not be counted as AUTO_CUT behavior.
        if (
            not isinstance(raw, dict)
            or raw.get("decision") != "AUTO_CUT"
            or not raw.get("effective_remove")
        ):
            continue
        start, end = raw.get("refined_start"), raw.get("refined_end")
        if start is None or end is None:
            raise ValueError(f"AUTO_CUT event is missing refined boundaries: {path}")
        try:
            interval = (float(start), float(end))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"AUTO_CUT event has invalid refined boundaries: {path}") from exc
        if not valid_interval(interval):
            raise ValueError(f"AUTO_CUT event has invalid refined boundaries: {path}")
        result.append(interval)
    return result


def _project_timing_metrics(project: Path) -> dict[str, float]:
    """Read persisted stage realtime factors when a manifest references a project."""

    project_file = project.resolve() / "project.json"
    if not project_file.is_file():
        return {}
    try:
        value = json.loads(project_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    stages = value.get("stages", {}) if isinstance(value, dict) else {}
    if not isinstance(stages, dict):
        return {}
    result: dict[str, float] = {}
    for stage_name, metric_name in (("analysis", "analysis_realtime_factor"), ("render", "render_realtime_factor")):
        stage = stages.get(stage_name)
        if not isinstance(stage, dict):
            continue
        metric = _optional_metric(stage.get("realtime_factor"), metric_name)
        if metric is not None:
            result[metric_name] = metric
    return result


def _optional_metric(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    try:
        metric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} must be a finite non-negative number when provided.") from exc
    if metric < 0 or not math.isfinite(metric):
        raise ValueError(f"{field_name} must be a finite non-negative number when provided.")
    return metric


def _intervals_match(left: Interval, right: Interval, tolerance: float) -> bool:
    return (
        abs(left[0] - right[0]) <= tolerance
        and abs(left[1] - right[1]) <= tolerance
    )
