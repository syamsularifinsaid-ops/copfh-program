from __future__ import annotations

import json

import pytest

from sermon_editor.analysis.calibration import CalibrationCase, evaluate_manifest, load_manifest


def test_calibration_reports_precision_recall_and_speech_gate() -> None:
    result = evaluate_manifest(
        [
            CalibrationCase(
                "fixture",
                predicted_events=((1.0, 1.4), (3.0, 3.5)),
                reference_events=((1.02, 1.38),),
                protected_speech=((3.0, 3.5),),
            )
        ],
        match_tolerance_seconds=0.1,
    )
    assert result.true_positive_events == 1
    assert result.false_positive_events == 1
    assert result.missed_events == 0
    assert result.precision == 0.5
    assert result.recall == 1.0
    assert result.false_auto_cut_count == 1
    assert result.damaged_speech_events == 1
    assert result.damaged_speech_seconds == 0.5
    assert result.false_speech_deletion_free is False


def test_calibration_reports_optional_realtime_factors() -> None:
    result = evaluate_manifest(
        [
            CalibrationCase(
                "timed",
                predicted_events=((1.0, 1.4),),
                reference_events=((1.0, 1.4),),
                protected_speech=(),
                analysis_realtime_factor=3.0,
                render_realtime_factor=1.5,
            ),
            CalibrationCase(
                "untimed",
                predicted_events=(),
                reference_events=(),
                protected_speech=(),
            ),
        ]
    )

    assert result.mean_analysis_realtime_factor == 3.0
    assert result.mean_render_realtime_factor == 1.5
    assert result.case_results[0]["analysis_realtime_factor"] == 3.0


def test_project_calibration_excludes_manual_review_override(tmp_path) -> None:
    project = tmp_path / "fixture.sermonedit"
    analysis = project / "analysis"
    analysis.mkdir(parents=True)
    (project / "project.json").write_text(
        json.dumps(
            {
                "stages": {
                    "analysis": {"realtime_factor": 2.5},
                    "render": {"realtime_factor": 1.25},
                }
            }
        ),
        encoding="utf-8",
    )
    (analysis / "timeline.json").write_text(
        json.dumps(
            {
                "events": [
                    {
                        "decision": "AUTO_CUT",
                        "effective_remove": True,
                        "refined_start": 1.0,
                        "refined_end": 1.4,
                    },
                    {
                        "decision": "REVIEW",
                        "effective_remove": True,
                        "refined_start": 3.0,
                        "refined_end": 3.5,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "project": str(project.relative_to(tmp_path)),
                        "reference_events": [[1.0, 1.4]],
                        "protected_speech": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    cases = load_manifest(manifest)
    assert cases[0].predicted_events == ((1.0, 1.4),)
    assert cases[0].analysis_realtime_factor == 2.5
    assert cases[0].render_realtime_factor == 1.25


def test_calibration_rejects_empty_or_unlabeled_manifest(tmp_path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"cases": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one labeled case"):
        load_manifest(empty)

    missing_labels = tmp_path / "missing-labels.json"
    missing_labels.write_text(
        json.dumps({"cases": [{"predicted_events": [], "reference_events": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reference_events and protected_speech"):
        load_manifest(missing_labels)


def test_calibration_requires_at_least_one_case() -> None:
    with pytest.raises(ValueError, match="at least one labeled case"):
        evaluate_manifest([])


def test_calibration_rejects_invalid_match_tolerance() -> None:
    case = CalibrationCase("fixture", (), (), ())
    with pytest.raises(ValueError, match="finite non-negative"):
        evaluate_manifest([case], match_tolerance_seconds=-0.1)
    with pytest.raises(ValueError, match="finite non-negative"):
        evaluate_manifest([case], match_tolerance_seconds=float("nan"))


def test_cli_calibration_does_not_silently_clamp_negative_tolerance(tmp_path) -> None:
    from sermon_editor.cli import _main

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "predicted_events": [],
                        "reference_events": [],
                        "protected_speech": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite non-negative"):
        _main(["calibrate", str(manifest), "--tolerance", "-0.1"])


def test_project_calibration_reports_missing_timeline(tmp_path) -> None:
    project = tmp_path / "missing.sermonedit"
    project.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "project": str(project.relative_to(tmp_path)),
                        "reference_events": [],
                        "protected_speech": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="analysis/timeline.json"):
        load_manifest(manifest)


def test_calibration_rejects_missing_project_even_with_explicit_predictions(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "project": "does-not-exist.sermonedit",
                        "predicted_events": [],
                        "reference_events": [],
                        "protected_speech": [],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="project directory does not exist"):
        load_manifest(manifest)


def test_calibration_unions_overlapping_protected_intervals() -> None:
    result = evaluate_manifest(
        [
            CalibrationCase(
                "overlap",
                predicted_events=((1.0, 3.0),),
                reference_events=(),
                protected_speech=((1.0, 2.0), (1.5, 2.5)),
            )
        ]
    )

    assert result.false_auto_cut_overlap_seconds == 1.5
    assert result.false_speech_deletion_free is False
