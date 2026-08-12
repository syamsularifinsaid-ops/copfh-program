"""Command-line entry point for the local editor."""

from __future__ import annotations

import argparse
import importlib.util
from importlib import metadata as importlib_metadata
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import SUPPORTED_NVENC_VIDEO_CODECS, load_config
from .diagnostics import doctor_exit_code, format_human_report, run_doctor
from .analysis.alignment import (
    DEFAULT_ALIGN_MODEL_NAMES,
    inspect_whisperx_runtime,
    whisperx_model_cache_present,
    whisperx_model_cache_root,
    whisperx_sentence_data_present,
)
from .analysis.waveform import WaveformError, WaveformFeatures, build_and_save_waveform_cache
from .analysis.asr import _local_whisper_model_complete
from .analysis.pipeline import AnalysisPipeline
from .analysis.calibration import evaluate_manifest, load_manifest
from .analysis.sed import DisabledSEDAdapter, JSONFrameScoreAdapter, inspect_panns_labels
from .analysis.vad import AnalysisDependencyError, _local_silero_model_resource
from .app import run as run_gui
from .export.bible import BibleCitationEngine
from .export.obs_overlay import (
    DEFAULT_CARD_HEIGHT,
    DEFAULT_CARD_WIDTH,
    resolve_overlay_verse,
    write_obs_overlay_bundle,
)
from .export.srt import transcript_to_edited_cues, transcript_to_source_cues, write_srt
from .export.chapters import ChapterCandidate, generate_chapters, validate_chapters, write_chapters
from .export.xml import write_fcp_xml
from .batch.jobs import BatchRunner, scan_media_files
from .media.render import build_render_plan, execute_render
from .media.validate import validate_output
from .media.vfr import build_vfr_plan
from .review.session import ReviewSession
from .review.play_queue import ReviewMode
from .project.timeline import TimestampMap, build_keep_ranges
from .utils.paths import sha256_file
from .utils.paths import atomic_write_text
from .media.ffmpeg import extract_analysis_audio, run_media_command_atomic
from .media.probe import probe_file, probe_payload
from .project.store import ProjectStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sermon-editor", description="Local sermon auto editor")
    subparsers = parser.add_subparsers(dest="command")
    doctor = subparsers.add_parser("doctor", help="run environment diagnostics")
    doctor.add_argument("--json", action="store_true", help="print machine-readable JSON")
    doctor.add_argument("--no-smoke", action="store_true", help="skip the CUDA FP16 smoke test")
    doctor.add_argument(
        "--allow-cpu",
        action="store_true",
        help="return success for diagnostics even when the GPU gate is blocked",
    )
    doctor.add_argument("--config", type=Path, help="optional YAML configuration for the hardware target gate")
    model_status = subparsers.add_parser(
        "model-status", help="inspect local analysis model assets without downloading"
    )
    model_status.add_argument(
        "--alignment-python",
        type=Path,
        help="optional isolated Python runtime for WhisperX (use that venv's python.exe)",
    )
    init = subparsers.add_parser("init", help="create a non-destructive .sermonedit project")
    init.add_argument("source", type=Path, help="source MP4/MOV/MKV/M4V")
    init.add_argument("--project", type=Path, help="optional project directory")
    init.add_argument("--no-frame-inspection", action="store_true", help="skip the bounded ffprobe frame check")
    init.add_argument("--config", type=Path, help="optional YAML configuration to store with the project")
    init.add_argument("--json", action="store_true", help="print machine-readable JSON")
    probe = subparsers.add_parser("probe", help="inspect source media with ffprobe")
    probe.add_argument("source", type=Path)
    probe.add_argument("--no-frame-inspection", action="store_true")
    probe.add_argument("--json", action="store_true")
    audio = subparsers.add_parser("extract-audio", help="extract project-side mono PCM analysis audio")
    audio.add_argument("source", type=Path)
    audio.add_argument("--project", type=Path, help="existing or new project directory")
    audio.add_argument("--sample-rate", type=int, default=48_000)
    waveform = subparsers.add_parser("waveform", help="build the cached waveform feature grid")
    waveform.add_argument("source", type=Path)
    waveform.add_argument("--project", type=Path, help="existing or new project directory")
    waveform.add_argument("--hop", type=float, default=0.010)
    waveform.add_argument("--sample-rate", type=int, default=48_000)
    waveform.add_argument("--json", action="store_true")
    analyze = subparsers.add_parser("analyze", help="run VAD -> ASR -> SED -> protected timeline")
    analyze.add_argument("project", type=Path, help=".sermonedit project directory")
    analyze.add_argument("--sed-json", type=Path, help="explicit local SED frame-score JSON adapter")
    analyze.add_argument("--sed-checkpoint", type=Path, help="explicit local PANNs checkpoint")
    analyze.add_argument(
        "--sed-labels",
        type=Path,
        help=(
            "explicit local AudioSet labels CSV; panns-inference runtime requires "
            "%%USERPROFILE%%/panns_data/class_labels_indices.csv"
        ),
    )
    analyze.add_argument(
        "--alignment",
        choices=("none", "whisperx"),
        help="alignment override (default: WhisperX; failure falls back to faster-whisper timestamps)",
    )
    analyze.add_argument(
        "--alignment-python",
        type=Path,
        help="optional isolated Python runtime for WhisperX (use that venv's python.exe)",
    )
    analyze.add_argument("--config", type=Path, help="optional YAML configuration")
    analyze.add_argument(
        "--skip-sed",
        action="store_true",
        help="explicitly disable SED and produce a speech/transcript review timeline",
    )
    analyze.add_argument("--json", action="store_true")
    gui = subparsers.add_parser("gui", help="open the Windows review UI")
    gui.add_argument("project", nargs="?", type=Path, help="optional .sermonedit project directory")
    gui.add_argument(
        "--alignment-python",
        type=Path,
        help="optional isolated Python runtime for WhisperX (use that venv's python.exe)",
    )
    render = subparsers.add_parser("render", help="render effective KEEP ranges to a new file")
    render.add_argument("project", type=Path)
    render.add_argument("--output", type=Path)
    render.add_argument("--config", type=Path, help="optional YAML configuration override")
    render.add_argument(
        "--video-codec",
        choices=SUPPORTED_NVENC_VIDEO_CODECS,
        help="explicit NVENC output codec override (default: stored media.video_codec)",
    )
    render.add_argument("--allow-software-fallback", action="store_true")
    render.add_argument("--json", action="store_true")
    export_srt = subparsers.add_parser("export-srt", help="export source and edited SRT files")
    export_srt.add_argument("project", type=Path)
    export_srt.add_argument(
        "--bible-majesty",
        type=Path,
        help="local Majesty .bbl.mybible corpus used for exact Korean Bible quotations",
    )
    export_srt.add_argument(
        "--bible-kjv",
        type=Path,
        help="optional local KJV.SQLite3 corpus used to validate verse keys",
    )
    export_srt.add_argument(
        "--no-bible",
        action="store_true",
        help="export the raw ASR transcript without Bible citation enrichment",
    )
    export_srt.add_argument("--json", action="store_true")
    obs_overlay = subparsers.add_parser(
        "obs-overlay", help="generate fixed-size OBS browser cards for one main and one reference verse"
    )
    obs_overlay.add_argument("project", type=Path, help=".sermonedit project directory")
    obs_overlay.add_argument("--main-reference", required=True, help="one Bible verse, for example 마태복음 4:23")
    obs_overlay.add_argument("--reference-reference", required=True, help="one Bible verse for the reference card")
    obs_overlay.add_argument("--main-text", help="optional manually verified main-verse text")
    obs_overlay.add_argument("--reference-text", help="optional manually verified reference-verse text")
    obs_overlay.add_argument("--bible-majesty", type=Path, help="local Majesty corpus used when text is omitted")
    obs_overlay.add_argument("--bible-kjv", type=Path, help="optional KJV corpus used for parallel key validation")
    obs_overlay.add_argument("--output-dir", type=Path, help="generated card directory (default: project exports)")
    obs_overlay.add_argument("--width", type=int, default=DEFAULT_CARD_WIDTH)
    obs_overlay.add_argument("--height", type=int, default=DEFAULT_CARD_HEIGHT)
    obs_overlay.add_argument("--json", action="store_true")
    proxy = subparsers.add_parser("proxy", help="create a CFR preview proxy for a VFR project")
    proxy.add_argument("project", type=Path)
    proxy.add_argument("--output", type=Path)
    proxy.add_argument("--codec", default="h264_nvenc")
    proxy.add_argument("--config", type=Path, help="optional YAML configuration override")
    proxy.add_argument("--json", action="store_true")
    review = subparsers.add_parser("review", help="inspect or persist a candidate review action")
    review.add_argument("project", type=Path)
    review.add_argument("--action", choices=("list", "approve", "reject", "reset", "approve-safe"), default="list")
    review.add_argument("--event-id")
    review.add_argument("--mode", choices=tuple(mode.value for mode in ReviewMode), default=ReviewMode.REVIEW_ONLY.value)
    review.add_argument("--json", action="store_true")
    export_xml = subparsers.add_parser("export-xml", help="export an editable FCP XML timeline")
    export_xml.add_argument("project", type=Path)
    export_xml.add_argument("--output", type=Path)
    export_xml.add_argument("--fps", type=float)
    export_xml.add_argument("--width", type=int)
    export_xml.add_argument("--height", type=int)
    export_xml.add_argument("--sequence-name", default="Sermon Auto Editor Timeline")
    export_xml.add_argument("--json", action="store_true")
    chapters = subparsers.add_parser("chapters", help="generate editable YouTube chapter files")
    chapters.add_argument("project", type=Path)
    chapters.add_argument("--output-dir", type=Path)
    chapters.add_argument("--minimum-spacing", type=float, default=30.0)
    chapters.add_argument("--input-json", type=Path, help="reuse a manually edited chapters.json before export")
    chapters.add_argument("--json", action="store_true")
    validate = subparsers.add_parser("validate", help="validate a rendered media file")
    validate.add_argument("output", type=Path)
    validate.add_argument("--expected-duration", type=float)
    validate.add_argument("--source", type=Path)
    validate.add_argument("--require-cfr", action="store_true")
    validate.add_argument("--json", action="store_true")
    batch = subparsers.add_parser("batch", help="sequentially analyze all media in a folder")
    batch.add_argument("directory", type=Path)
    batch.add_argument("--state", type=Path, help="batch state JSON (default: .sermonedit-batch.json)")
    batch.add_argument("--config", type=Path)
    batch.add_argument("--sed-json", type=Path)
    batch.add_argument("--sed-checkpoint", type=Path)
    batch.add_argument(
        "--sed-labels",
        type=Path,
        help="explicit local AudioSet labels CSV (runtime path must be %%USERPROFILE%%/panns_data)",
    )
    batch.add_argument("--skip-sed", action="store_true")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--json", action="store_true")
    calibrate = subparsers.add_parser("calibrate", help="evaluate a user-owned labeled validation manifest")
    calibrate.add_argument("manifest", type=Path)
    calibrate.add_argument("--tolerance", type=float, default=0.25)
    calibrate.add_argument("--json", action="store_true")
    return parser


def _main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        config = load_config(args.config) if args.config else None
        report = run_doctor(
            run_smoke=not args.no_smoke,
            expected_gpu_name_contains=(config.hardware.expected_gpu_name_contains if config else "RTX 5060 Ti"),
            required_compute_capability_major=(
                config.hardware.require_cuda_compute_capability_major if config else 12
            ),
        )
        print(report.to_json() if args.json else format_human_report(report))
        return doctor_exit_code(report, allow_cpu=args.allow_cpu)
    if args.command == "model-status":
        value = _model_status(args.alignment_python)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return 0 if value["asr"]["ready"] and value["vad"]["ready"] else 2
    if args.command == "probe":
        result = probe_file(args.source, inspect_frames=not args.no_frame_inspection)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) if args.json else _format_probe(result))
        return 0
    if args.command == "init":
        config = load_config(args.config)
        result = probe_file(
            args.source,
            inspect_frames=not args.no_frame_inspection and config.media.detect_vfr,
        )
        store = ProjectStore.create(
            args.source,
            probe=result,
            config=config,
            directory=args.project,
        )
        payload = {
            "project": str(store.directory),
            "source": str(args.source.resolve()),
            "sha256": store.payload()["source"]["sha256"],
            "vfr": result.frame_rate.classification,
            "duration_seconds": result.duration_seconds,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _format_init(payload))
        return 0
    if args.command == "extract-audio":
        if args.project and Path(args.project).joinpath("project.json").is_file():
            store = ProjectStore.load(args.project)
        else:
            store = ProjectStore.for_source(args.source) if not args.project else ProjectStore(args.project)
        if not store.project_file.is_file():
            probe = probe_file(args.source)
            store = ProjectStore.create(args.source, probe=probe, directory=args.project)
        store.verify_source(strict=True)
        source = store.source_path()
        output = store.cache_dir / "analysis.wav"
        extract_analysis_audio(source, output, sample_rate=args.sample_rate)
        store.record_stage(
            "analysis_audio",
            {
                "path": str(output),
                "sample_rate": args.sample_rate,
                "channels": 1,
                "encoding": "pcm_s16le",
                "source_sha256": sha256_file(source),
                "audio_sha256": sha256_file(output),
            },
        )
        print(str(output))
        return 0
    if args.command == "waveform":
        if args.project and Path(args.project).joinpath("project.json").is_file():
            store = ProjectStore.load(args.project)
        else:
            store = ProjectStore.for_source(args.source) if not args.project else ProjectStore(args.project)
        if not store.project_file.is_file():
            probe = probe_file(args.source)
            store = ProjectStore.create(args.source, probe=probe, directory=args.project)
        store.verify_source(strict=True)
        source = store.source_path()
        audio = store.cache_dir / "analysis.wav"
        if not audio.is_file():
            extract_analysis_audio(source, audio, sample_rate=args.sample_rate)
            store.record_stage(
                "analysis_audio",
                {
                    "path": str(audio),
                    "sample_rate": args.sample_rate,
                    "channels": 1,
                    "encoding": "pcm_s16le",
                    "source_sha256": sha256_file(source),
                    "audio_sha256": sha256_file(audio),
                },
            )
        cache = store.analysis_dir / "waveform.json"
        features = build_and_save_waveform_cache(audio, cache, hop_seconds=args.hop)
        store.record_stage(
            "waveform",
            {
                "path": str(cache),
                "hop_seconds": features.hop_seconds,
                "frames": len(features.rms),
                "duration_seconds": features.duration_seconds,
                "source_audio_sha256": features.source_sha256,
            },
        )
        value = {
            "project": str(store.directory),
            "cache": str(cache),
            "sample_rate": features.sample_rate,
            "hop_seconds": features.hop_seconds,
            "frames": len(features.rms),
            "duration_seconds": features.duration_seconds,
        }
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_waveform(value))
        return 0
    if args.command == "analyze":
        store = ProjectStore.load(args.project)
        config = load_config(args.config) if args.config else store.read_config()
        if args.alignment:
            config = replace(
                config,
                alignment=replace(
                    config.alignment,
                    enabled=args.alignment == "whisperx",
                    backend=args.alignment,
                ),
            )
        if args.alignment_python:
            config = replace(
                config,
                alignment=replace(
                    config.alignment,
                    python_path=str(args.alignment_python),
                ),
            )
        if args.sed_json and (args.sed_checkpoint or args.sed_labels):
            raise ValueError("--sed-json cannot be combined with PANNs checkpoint/label options.")
        if args.sed_checkpoint or args.sed_labels:
            config = replace(
                config,
                sed=replace(
                    config.sed,
                    checkpoint_path=str(args.sed_checkpoint) if args.sed_checkpoint else config.sed.checkpoint_path,
                    labels_path=str(args.sed_labels) if args.sed_labels else config.sed.labels_path,
                ),
            )
        _ensure_analysis_inputs(store, config)
        sed = JSONFrameScoreAdapter(args.sed_json) if args.sed_json else None
        if args.skip_sed and sed is not None:
            raise ValueError("--skip-sed and --sed-json cannot be used together.")
        if args.skip_sed:
            config = replace(config, sed=replace(config.sed, backend="disabled"))
            sed = DisabledSEDAdapter()
        artifacts = AnalysisPipeline(sed=sed, config=config).run(store)
        alignment_value: dict[str, object] = {}
        alignment_path = store.analysis_dir / "alignment.json"
        try:
            raw_alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
            if isinstance(raw_alignment, dict):
                alignment_value = {
                    key: raw_alignment.get(key)
                    for key in (
                        "status",
                        "backend",
                        "model_version",
                        "confidence",
                        "fallback_used",
                        "word_timestamp_source",
                        "error",
                    )
                }
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            alignment_value = {"status": "UNKNOWN"}
        value = {
            "project": artifacts.project,
            "timeline": artifacts.timeline_path,
            "events": len(artifacts.events),
            "auto_cuts": sum(1 for event in artifacts.events if event.effective_remove),
            "protected_intervals": len(artifacts.protected_speech),
            "alignment": alignment_value,
        }
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_analysis(value))
        return 0
    if args.command == "gui":
        return run_gui(args.project, alignment_python=args.alignment_python)
    if args.command == "render":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        config = load_config(args.config) if args.config else store.read_config()
        session = ReviewSession.load(store)
        payload = store.payload()
        probe = payload.get("probe") or {}
        duration = float(probe.get("duration_seconds") or 0.0)
        if duration <= 0:
            raise RuntimeError("Project probe duration is missing.")
        removals = [
            (float(event["refined_start"]), float(event["refined_end"]))
            for event in session.events
            if event.get("effective_remove") and event.get("refined_start") is not None and event.get("refined_end") is not None
        ]
        keep = build_keep_ranges(duration, removals)
        frame_rate = probe.get("frame_rate") or {}
        classification = str(frame_rate.get("classification") or "UNKNOWN").upper()
        if classification == "UNKNOWN" and not config.media.vfr_render_to_cfr:
            raise RuntimeError(
                "Cannot render UNKNOWN frame-rate media while media.vfr_render_to_cfr is disabled."
            )
        is_vfr = classification in {"VFR", "UNKNOWN"} and config.media.vfr_render_to_cfr
        fps = frame_rate.get("average_fps") or frame_rate.get("nominal_fps")
        from .diagnostics import inspect_ffmpeg, inspect_nvenc, nvenc_encoder_available

        ffmpeg_status = inspect_ffmpeg("ffmpeg")
        nvenc = inspect_nvenc(ffmpeg_status)
        output = args.output or store.exports_dir / "edited.mp4"
        video_codec = args.video_codec or config.media.video_codec
        plan = build_render_plan(
            store.source_path(),
            output,
            source_duration_seconds=duration,
            keep_ranges=keep,
            target_fps=float(fps) if fps else None,
            is_vfr_source=is_vfr,
            frame_rate_classification=classification,
            nvenc_available=nvenc_encoder_available(nvenc, video_codec),
            video_codec=video_codec,
            allow_software_fallback=args.allow_software_fallback,
        )
        source_sha256_before = sha256_file(store.source_path())
        render_started = time.perf_counter()
        validation = execute_render(plan, source_sha256_before=source_sha256_before)
        render_elapsed_seconds = max(0.0, time.perf_counter() - render_started)
        store.record_stage(
            "render",
            {
                "path": validation.output_path,
                "valid": validation.valid,
                "video_codec": plan.video_codec,
                "audio_codec": plan.audio_codec,
                "source_sha256": source_sha256_before,
                "av_delta_seconds": validation.av_delta_seconds,
                "duration_seconds": validation.duration_seconds,
                "elapsed_seconds": render_elapsed_seconds,
                "realtime_factor": (
                    validation.duration_seconds / render_elapsed_seconds
                    if validation.duration_seconds is not None and render_elapsed_seconds
                    else None
                ),
            },
        )
        realtime_factor = (
            validation.duration_seconds / render_elapsed_seconds
            if validation.duration_seconds is not None and render_elapsed_seconds
            else None
        )
        result = {
            "output": validation.output_path,
            "duration": validation.duration_seconds,
            "valid": validation.valid,
            "elapsed_seconds": render_elapsed_seconds,
            "realtime_factor": realtime_factor,
            "av_delta_seconds": validation.av_delta_seconds,
            "source_unchanged": validation.source_unchanged,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else validation.output_path)
        return 0
    if args.command == "export-srt":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        transcript_path = store.analysis_dir / "transcript.json"
        if not transcript_path.is_file():
            raise RuntimeError(f"Transcript cache is missing: {transcript_path}")
        from .analysis.asr import Transcript

        transcript = Transcript.load(transcript_path)
        session = ReviewSession.load(store)
        probe = store.payload().get("probe") or {}
        duration = float(probe.get("duration_seconds") or 0.0)
        removals = [
            (float(event["refined_start"]), float(event["refined_end"]))
            for event in session.events
            if event.get("effective_remove") and event.get("refined_start") is not None and event.get("refined_end") is not None
        ]
        timestamp_map = TimestampMap.from_keep_ranges(duration, build_keep_ranges(duration, removals))
        source_path = store.exports_dir / "source.srt"
        edited_path = store.exports_dir / "edited.srt"
        source_cues = transcript_to_source_cues(transcript)
        edited_cues = transcript_to_edited_cues(transcript, timestamp_map)
        config = store.read_config()
        bible_engine = None
        bible_citations = []
        bible_enabled = bool(config.bible.enabled or args.bible_majesty or args.bible_kjv)
        if not args.no_bible and bible_enabled:
            majesty_path = args.bible_majesty or config.bible.majesty_path
            kjv_path = args.bible_kjv or config.bible.kjv_path
            if not majesty_path:
                raise RuntimeError(
                    "Bible citation export is enabled but bible.majesty_path is not configured."
                )
            bible_engine = BibleCitationEngine(
                majesty_path,
                kjv_path=kjv_path,
                include_version_label=config.bible.include_version_label,
                strict_parallel_keys=config.bible.strict_parallel_keys,
            )
            raw_source_path = store.exports_dir / "source.asr.srt"
            raw_edited_path = store.exports_dir / "edited.asr.srt"
            write_srt(raw_source_path, source_cues)
            write_srt(raw_edited_path, edited_cues)
            source_cues, source_citations = bible_engine.annotate_cues(
                source_cues, deduplicate=config.bible.deduplicate_references
            )
            edited_cues, edited_citations = bible_engine.annotate_cues(
                edited_cues, deduplicate=config.bible.deduplicate_references
            )
            # The edited SRT is the deliverable used with edited.mp4. Prefer
            # its cue locations in the audit, while retaining source matches
            # when a cut removed the reference cue.
            citation_by_reference = {}
            for citation in (*source_citations, *edited_citations):
                citation_by_reference.setdefault(citation.reference, citation.to_dict())
            bible_citations = list(citation_by_reference.values())
            atomic_write_text(
                store.exports_dir / "bible_citations.json",
                json.dumps(
                    {
                        "display_corpus": str(bible_engine.majesty_path),
                        "validation_corpus": str(bible_engine.kjv_path) if bible_engine.kjv_path else None,
                        "citations": bible_citations,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
        write_srt(source_path, source_cues)
        write_srt(edited_path, edited_cues)
        result = {
            "source_srt": str(source_path),
            "edited_srt": str(edited_path),
            "bible_enabled": bool(bible_engine),
            "bible_citations": len(bible_citations),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else f"{source_path}\n{edited_path}")
        return 0
    if args.command == "obs-overlay":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        config = store.read_config()
        majesty_path = args.bible_majesty or config.bible.majesty_path
        kjv_path = args.bible_kjv or config.bible.kjv_path
        needs_engine = not (
            args.main_text and str(args.main_text).strip()
            and args.reference_text and str(args.reference_text).strip()
        )
        engine = None
        if needs_engine:
            if not majesty_path:
                raise RuntimeError(
                    "OBS 성경 카드 본문이 비어 있으므로 bible.majesty_path가 필요합니다. "
                    "두 --*-text 옵션을 함께 지정할 수도 있습니다."
                )
            engine = BibleCitationEngine(
                majesty_path,
                kjv_path=kjv_path,
                include_version_label=config.bible.include_version_label,
                strict_parallel_keys=config.bible.strict_parallel_keys,
            )
        main = resolve_overlay_verse(
            args.main_reference,
            label="본문 말씀",
            engine=engine,
            text=args.main_text,
        )
        reference = resolve_overlay_verse(
            args.reference_reference,
            label="참조 말씀",
            engine=engine,
            text=args.reference_text,
        )
        output_dir = (args.output_dir or store.exports_dir / "obs_bible_overlay").resolve()
        bundle = write_obs_overlay_bundle(
            output_dir,
            main=main,
            reference=reference,
            width=args.width,
            height=args.height,
        )
        store.record_stage(
            "obs_overlay",
            {
                "output_dir": bundle.output_dir,
                "width": bundle.width,
                "height": bundle.height,
                "main_reference": main.reference,
                "reference_reference": reference.reference,
                "main_source": main.source,
                "reference_source": reference.source,
                "main_html": bundle.main_html,
                "reference_html": bundle.reference_html,
                "preview_html": bundle.preview_html,
            },
        )
        value = {
            **bundle.to_dict(),
            "main": main.to_dict(),
            "reference": reference.to_dict(),
        }
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_obs_overlay(value))
        return 0
    if args.command == "proxy":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        config = load_config(args.config) if args.config else store.read_config()
        probe = _project_probe(store)
        output = (args.output or store.cache_dir / "preview_cfr.mp4").resolve()
        plan = build_vfr_plan(
            probe,
            output,
            preview_codec=args.codec,
            create_preview_proxy=config.media.create_cfr_preview_proxy_for_vfr,
            render_to_cfr=config.media.vfr_render_to_cfr,
        )
        if plan.command is None:
            if plan.classification == "UNKNOWN":
                raise RuntimeError(
                    "Frame-rate classification is UNKNOWN and no positive target FPS is available; "
                    "CFR preview cannot be generated safely."
                )
            raise RuntimeError("The source is not classified as VFR; a CFR preview proxy is not required.")
        output.parent.mkdir(parents=True, exist_ok=True)
        source_sha256_before = sha256_file(store.source_path())
        def validate_proxy_candidate(candidate: Path) -> None:
            candidate_validation = validate_output(
                candidate,
                source=store.source_path(),
                source_sha256_before=source_sha256_before,
                require_cfr=True,
            )
            if not candidate_validation.valid:
                raise RuntimeError(
                    "CFR preview failed validation: " + "; ".join(candidate_validation.errors)
                )

        run_media_command_atomic(
            plan.command,
            output,
            timeout=3600.0,
            validator=validate_proxy_candidate,
        )
        validation = validate_output(
            output,
            source=store.source_path(),
            source_sha256_before=source_sha256_before,
            require_cfr=True,
        )
        if not validation.valid:
            raise RuntimeError("CFR preview failed validation: " + "; ".join(validation.errors))
        store.record_stage(
            "preview_proxy",
            {
                "path": str(output),
                "classification": plan.classification,
                "target_fps": plan.target_fps,
                "codec": args.codec,
                "valid": validation.valid,
                "av_delta_seconds": validation.av_delta_seconds,
            },
        )
        value = {
            "proxy": str(output),
            "classification": plan.classification,
            "target_fps": plan.target_fps,
            "valid": validation.valid,
            "av_delta_seconds": validation.av_delta_seconds,
        }
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else str(output))
        return 0
    if args.command == "review":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        session = ReviewSession.load(store)
        if args.action == "approve-safe":
            changed = session.approve_all_safe()
            value = {"action": args.action, "changed": changed}
        elif args.action == "list":
            mode = ReviewMode(args.mode)
            value = {
                "mode": mode.value,
                "items": [asdict(item) for item in session.queue(mode)],
                "events": len(session.events),
            }
        else:
            if not args.event_id:
                raise ValueError(f"--event-id is required for review action: {args.action}")
            action_state = {"approve": "APPROVED", "reject": "REJECTED", "reset": "PENDING"}[args.action]
            session.set_user_state(args.event_id, action_state)
            value = {"action": args.action, "event_id": args.event_id, "state": action_state}
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_review(value))
        return 0
    if args.command == "export-xml":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        session = ReviewSession.load(store)
        probe = _project_probe(store)
        duration = _probe_duration(probe)
        mapping = _project_timestamp_map(store, session, duration)
        video = probe.video_stream or {}
        # XML sequences need a stable editor frame rate. For VFR sources use
        # the nominal rate first; the average observed rate may be a fractional
        # sampling artifact that cannot be represented by FCP XML's timebase.
        frame_rate = probe.frame_rate.nominal_fps or probe.frame_rate.average_fps
        fps = float(args.fps or frame_rate or 30.0)
        width = int(args.width or video.get("width") or 1920)
        height = int(args.height or video.get("height") or 1080)
        output = (args.output or store.exports_dir / "timeline.xml").resolve()
        write_fcp_xml(
            output,
            source_path=store.source_path(),
            source_duration_seconds=duration,
            timestamp_map=mapping,
            fps=fps,
            width=width,
            height=height,
            sequence_name=args.sequence_name,
        )
        value = {"xml": str(output), "fps": fps, "width": width, "height": height, "clips": len(mapping.clips)}
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else str(output))
        return 0
    if args.command == "chapters":
        store = ProjectStore.load(args.project)
        store.verify_source(strict=True)
        duration = _probe_duration(_project_probe(store))
        session = ReviewSession.load(store)
        mapping = _project_timestamp_map(store, session, duration)
        if args.input_json:
            candidates = _load_chapter_candidates(args.input_json)
            candidates = validate_chapters(
                candidates,
                source_duration=duration,
                edited_duration=mapping.edited_duration,
            )
        else:
            transcript_path = store.analysis_dir / "transcript.json"
            if not transcript_path.is_file():
                raise RuntimeError(f"Transcript cache is missing: {transcript_path}")
            from .analysis.asr import Transcript

            transcript = Transcript.load(transcript_path)
            candidates = generate_chapters(
                transcript,
                mapping,
                minimum_spacing_seconds=float(args.minimum_spacing),
            )
            candidates = validate_chapters(
                candidates,
                source_duration=duration,
                edited_duration=mapping.edited_duration,
            )
        paths = write_chapters(args.output_dir or store.exports_dir, candidates)
        value = {"chapters": [item.to_dict() for item in candidates], "files": paths}
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else "\n".join(paths.values()))
        return 0
    if args.command == "validate":
        source_hash = None
        if args.source:
            source_hash = sha256_file(args.source)
        validation = validate_output(
            args.output,
            expected_duration_seconds=args.expected_duration,
            source=args.source,
            source_sha256_before=source_hash,
            require_cfr=args.require_cfr,
        )
        value = asdict(validation)
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_validation(value))
        return 0 if validation.valid else 2
    if args.command == "batch":
        config = load_config(args.config)
        if args.sed_json and (args.sed_checkpoint or args.sed_labels):
            raise ValueError("--sed-json cannot be combined with PANNs checkpoint/label options.")
        if args.sed_checkpoint or args.sed_labels:
            config = replace(
                config,
                sed=replace(
                    config.sed,
                    checkpoint_path=str(args.sed_checkpoint) if args.sed_checkpoint else config.sed.checkpoint_path,
                    labels_path=str(args.sed_labels) if args.sed_labels else config.sed.labels_path,
                ),
            )
        if args.skip_sed:
            config = replace(config, sed=replace(config.sed, backend="disabled"))
        sed = JSONFrameScoreAdapter(args.sed_json) if args.sed_json else None
        if args.skip_sed and sed is not None:
            raise ValueError("--skip-sed and --sed-json cannot be used together.")
        state_path = (args.state or args.directory / ".sermonedit-batch.json").resolve()

        def analyze_one(source: Path) -> str:
            project = ProjectStore.for_source(source, suffix=config.project_suffix)
            if project.project_file.is_file():
                project = ProjectStore.load(project.directory)
                project.verify_source(strict=True)
            else:
                project = ProjectStore.create(source, probe=probe_file(source), config=config, directory=project.directory)
            _ensure_analysis_inputs(project, config)
            AnalysisPipeline(
                sed=sed,
                config=config,
                cancel_event=runner.cancel_event,
            ).run(project)
            return str(project.directory)

        sources = scan_media_files(args.directory)
        runner = BatchRunner(analyze_one, state_path=state_path, resume=args.resume)
        runner.add_sources(sources)
        jobs = runner.run()
        value = {"state": str(state_path), "jobs": [asdict(job) for job in jobs]}
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_batch(value))
        return 0 if all(job.state.value in {"review_ready", "canceled"} for job in jobs) else 2
    if args.command == "calibrate":
        # Let the calibration layer reject negative/non-finite tolerances
        # explicitly instead of silently changing the evaluator's policy.
        result = evaluate_manifest(load_manifest(args.manifest), match_tolerance_seconds=args.tolerance)
        value = result.to_dict()
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else _format_calibration(value))
        return 0 if result.false_speech_deletion_free else 2
    build_parser().print_help()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI boundary with concise, non-zero failure reporting."""

    _configure_console_encoding()
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("ERROR: operation canceled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


def _configure_console_encoding() -> None:
    """Keep Korean/Unicode CLI output reliable on Windows code-page consoles."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="strict")
            except (OSError, ValueError):
                # Test capture streams and embedded consoles may not support
                # reconfiguration; their existing writer remains authoritative.
                pass


def _format_probe(probe: object) -> str:
    value = probe.to_dict()  # type: ignore[union-attr]
    lines = [
        f"Source: {value['source_path']}",
        f"Duration: {value['duration_seconds']} s",
        f"Format: {value['format_name'] or 'unknown'}",
        f"Video: {'yes' if value['video_stream'] else 'no'}",
        f"Audio streams: {len(value['audio_streams'])}",
        f"Frame rate: {value['frame_rate']['classification']} ({value['frame_rate']['reason']})",
    ]
    return "\n".join(lines)


def _format_init(value: dict[str, object]) -> str:
    return "\n".join(
        (
            f"Project: {value['project']}",
            f"Source: {value['source']}",
            f"SHA-256: {value['sha256']}",
            f"Duration: {value['duration_seconds']} s",
            f"Frame rate: {value['vfr']}",
        )
    )


def _format_waveform(value: dict[str, object]) -> str:
    return "\n".join(
        (
            f"Project: {value['project']}",
            f"Cache: {value['cache']}",
            f"Sample rate: {value['sample_rate']} Hz",
            f"Hop: {value['hop_seconds']} s",
            f"Frames: {value['frames']}",
            f"Duration: {value['duration_seconds']} s",
        )
    )


def _format_obs_overlay(value: dict[str, object]) -> str:
    return "\n".join(
        (
            f"OBS 카드 디렉터리: {value['output_dir']}",
            f"크기: {value['width']} x {value['height']} px",
            f"본문: {value['main']['reference']}",
            f"참조: {value['reference']['reference']}",
            f"본문 브라우저 소스: {value['main_html']}",
            f"참조 브라우저 소스: {value['reference_html']}",
            f"미리보기: {value['preview_html']}",
            f"OBS 사용법: {value['readme_txt']}",
        )
    )


def _format_analysis(value: dict[str, object]) -> str:
    alignment = value.get("alignment") if isinstance(value.get("alignment"), dict) else {}
    alignment_status = alignment.get("status", "UNKNOWN")
    alignment_line = (
        f"Alignment: {alignment_status} ({alignment.get('backend') or 'none'}; "
        f"source={alignment.get('word_timestamp_source') or 'unknown'}; "
        f"confidence={alignment.get('confidence')}; "
        f"model={alignment.get('model_version') or 'unknown'})"
    )
    if alignment.get("fallback_used"):
        alignment_line += " [FALLBACK: faster-whisper timestamps]"
    if alignment.get("error"):
        alignment_line += f" - {alignment['error']}"
    return "\n".join(
        (
            f"Project: {value['project']}",
            f"Timeline: {value['timeline']}",
            f"Events: {value['events']}",
            f"Automatic/effective cuts: {value['auto_cuts']}",
            f"Protected intervals: {value['protected_intervals']}",
            alignment_line,
        )
    )


def _project_probe(store: ProjectStore):
    payload = store.payload()
    stored = payload.get("probe")
    if isinstance(stored, dict) and isinstance(stored.get("raw"), dict):
        return probe_payload(stored["raw"], store.source_path())
    return probe_file(store.source_path())


def _ensure_analysis_inputs(store: ProjectStore, config) -> None:
    """Materialize the project-side audio and waveform stages before analysis."""

    store.verify_source(strict=True)
    source_sha256 = sha256_file(store.source_path())
    audio = store.cache_dir / "analysis.wav"
    stages = store.payload().get("stages", {})
    audio_stage = stages.get("analysis_audio") if isinstance(stages, dict) else None
    try:
        audio_current = (
            audio.is_file()
            and isinstance(audio_stage, dict)
            and audio_stage.get("source_sha256") == source_sha256
            and int(audio_stage.get("sample_rate", 0)) == int(config.waveform.sample_rate)
            and audio_stage.get("audio_sha256") == sha256_file(audio)
        )
    except (OSError, TypeError, ValueError):
        audio_current = False
    if not audio_current:
        extract_analysis_audio(store.source_path(), audio, sample_rate=config.waveform.sample_rate)
        store.record_stage(
            "analysis_audio",
            {
                "path": str(audio),
                "sample_rate": config.waveform.sample_rate,
                "channels": 1,
                "encoding": "pcm_s16le",
                "source_sha256": source_sha256,
                "audio_sha256": sha256_file(audio),
            },
        )
    waveform = store.analysis_dir / "waveform.json"
    waveform_current = False
    if waveform.is_file():
        try:
            features = WaveformFeatures.load(waveform)
            waveform_current = (
                features.source_audio == str(audio.resolve())
                and features.source_sha256 == sha256_file(audio)
                and abs(features.hop_seconds - config.waveform.hop_seconds) <= 1e-6
            )
        except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError, WaveformError):
            waveform_current = False
    if not waveform_current:
        features = build_and_save_waveform_cache(
            audio,
            waveform,
            hop_seconds=config.waveform.hop_seconds,
        )
        store.record_stage(
            "waveform",
            {
                "path": str(waveform),
                "hop_seconds": features.hop_seconds,
                "frames": len(features.rms),
                "duration_seconds": features.duration_seconds,
                "source_audio_sha256": features.source_sha256,
            },
        )


def _probe_duration(probe: object) -> float:
    duration = getattr(probe, "duration_seconds", None)
    if duration is None or float(duration) <= 0:
        raise RuntimeError("Project probe duration is missing or invalid.")
    return float(duration)


def _effective_removals(session: ReviewSession) -> list[tuple[float, float]]:
    removals: list[tuple[float, float]] = []
    for event in session.events:
        if not event.get("effective_remove"):
            continue
        start, end = event.get("refined_start"), event.get("refined_end")
        if start is None or end is None:
            continue
        removals.append((float(start), float(end)))
    return removals


def _project_timestamp_map(store: ProjectStore, session: ReviewSession, duration: float) -> TimestampMap:
    return TimestampMap.from_keep_ranges(duration, build_keep_ranges(duration, _effective_removals(session)))


def _format_review(value: dict[str, object]) -> str:
    if "items" in value:
        items = value.get("items") or []
        if not items:
            return "No review items."
        return "\n".join(
            f"{item['event_id']} {item['event_start']:.3f}-{item['event_end']:.3f}s "
            f"{item['decision']} {item['user_state']}"
            for item in items
        )
    return " ".join(f"{key}={item}" for key, item in value.items())


def _format_validation(value: dict[str, object]) -> str:
    lines = [
        f"Valid: {value['valid']}",
        f"Output: {value['output_path']}",
        f"Duration: {value['duration_seconds']} s",
        f"A/V delta: {value['av_delta_seconds']} s",
        f"Source unchanged: {value['source_unchanged']}",
    ]
    errors = value.get("errors") or []
    if errors:
        lines.append("Errors:")
        lines.extend(f"- {error}" for error in errors)
    return "\n".join(lines)


def _format_batch(value: dict[str, object]) -> str:
    lines = [f"State: {value['state']}"]
    for job in value.get("jobs", []):
        lines.append(f"{job['state']}: {job['source']}" + (f" -> {job['project']}" if job.get("project") else ""))
        if job.get("error"):
            lines.append(f"  {job['error']}")
    return "\n".join(lines)


def _format_calibration(value: dict[str, object]) -> str:
    return "\n".join(
        (
            f"Cases: {value['cases']}",
            f"Precision: {float(value['precision']):.3f}",
            f"Recall: {float(value['recall']):.3f}",
            f"Mean boundary error: {value['mean_boundary_error_seconds']} s",
            f"False AUTO_CUT count: {value['false_auto_cut_count']}",
            f"False speech deletion overlap: {value['false_auto_cut_overlap_seconds']} s",
            f"Mean analysis realtime factor: {value['mean_analysis_realtime_factor']}",
            f"Mean render realtime factor: {value['mean_render_realtime_factor']}",
            f"False speech deletion free: {value['false_speech_deletion_free']}",
        )
    )


def _model_status(alignment_python: str | Path | None = None) -> dict[str, object]:
    cache_root = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache")) / "huggingface" / "hub",
        )
    )
    asr_models = sorted(
        path.name
        for path in cache_root.glob("models--Systran--faster-whisper-*")
        if path.is_dir()
    )
    asr_installed = importlib.util.find_spec("faster_whisper") is not None
    large_v3_root = cache_root / "models--Systran--faster-whisper-large-v3" / "snapshots"
    large_v3_cache_present = any(
        _local_whisper_model_complete(snapshot)
        for snapshot in large_v3_root.iterdir()
        if snapshot.is_dir()
    ) if large_v3_root.is_dir() else False
    vad_installed = importlib.util.find_spec("silero_vad") is not None
    vad_resource: str | None = None
    vad_error: str | None = None
    if vad_installed:
        try:
            vad_resource = _local_silero_model_resource()
        except AnalysisDependencyError as exc:
            vad_error = str(exc)
    panns_root = Path.home() / "panns_data"
    checkpoint = panns_root / "Cnn14_DecisionLevelMax_mAP=0.385.pth"
    labels = panns_root / "class_labels_indices.csv"
    label_report = inspect_panns_labels(labels)
    checkpoint_ready = checkpoint.is_file() and checkpoint.stat().st_size >= 300_000_000
    panns_installed = importlib.util.find_spec("panns_inference") is not None
    whisperx_installed = importlib.util.find_spec("whisperx") is not None
    try:
        whisperx_version = importlib_metadata.version("whisperx")
    except importlib_metadata.PackageNotFoundError:
        whisperx_version = "not-installed"
    except Exception:
        whisperx_version = "unknown"
    whisperx_model_name = DEFAULT_ALIGN_MODEL_NAMES.get("ko", "whisperx-default-align-model")
    whisperx_cache_root = whisperx_model_cache_root(cache_root, "ko")
    whisperx_model_cache_ready = whisperx_model_cache_present(cache_root, "ko")
    whisperx_sentence_data_ready = whisperx_sentence_data_present()
    isolated_whisperx = inspect_whisperx_runtime(alignment_python) if alignment_python else None
    effective_whisperx_installed = whisperx_installed or bool(
        isolated_whisperx and isolated_whisperx.get("installed")
    )
    effective_whisperx_version = (
        whisperx_version
        if whisperx_installed
        else str((isolated_whisperx or {}).get("version") or whisperx_version)
    )
    effective_sentence_data_ready = whisperx_sentence_data_ready or bool(
        isolated_whisperx and isolated_whisperx.get("sentence_data_present")
    )
    return {
        "asr": {
            "installed": asr_installed,
            "cached_models": asr_models,
            "large_v3_cache_present": large_v3_cache_present,
            "ready": asr_installed and large_v3_cache_present,
            "automatic_download": False,
        },
        "vad": {
            "installed": vad_installed,
            "package": "silero-vad",
            "model_resource": vad_resource,
            "model_resource_present": vad_resource is not None,
            "error": vad_error,
            "ready": vad_installed and vad_resource is not None,
            "automatic_download": False,
        },
        "alignment": {
            "backend": "whisperx",
            "installed": effective_whisperx_installed,
            "local_installed": whisperx_installed,
            "version": effective_whisperx_version,
            "default_korean_model": whisperx_model_name,
            "model_cache_root": str(whisperx_cache_root),
            "model_cache_present": whisperx_model_cache_ready,
            "sentence_data_present": effective_sentence_data_ready,
            "isolated_runtime": isolated_whisperx,
            "ready": effective_whisperx_installed
            and whisperx_model_cache_ready
            and effective_sentence_data_ready,
            "required_by_default": False,
            "automatic_download": False,
        },
        "sed": {
            "installed": panns_installed,
            "checkpoint": str(checkpoint),
            "checkpoint_present": checkpoint_ready,
            "labels": str(labels),
            "labels_present": labels.is_file(),
            "labels_valid": bool(label_report["valid"]),
            "target_labels": ["Cough", "Throat clearing"],
            "labels_found": label_report["found"],
            "labels_missing": label_report["missing"],
            "label_error": label_report["error"],
            "ready": panns_installed and checkpoint_ready and bool(label_report["valid"]),
            "automatic_download": False,
        },
    }


def _load_chapter_candidates(path: str | Path) -> tuple[ChapterCandidate, ...]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not load chapter JSON: {path}: {exc}") from exc
    if not isinstance(value, list):
        raise ValueError("Chapter JSON must contain a list.")
    result: list[ChapterCandidate] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid chapter entry: {item!r}")
        try:
            source = float(item.get("source_seconds", item.get("edited_seconds", 0.0)))
            edited = float(item["edited_seconds"])
            title = " ".join(str(item["title"]).strip().split())
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid chapter entry: {item!r}") from exc
        if not math.isfinite(source) or not math.isfinite(edited):
            raise ValueError(f"Chapter timestamps must be finite: {item!r}")
        if source < 0 or edited < 0:
            raise ValueError(f"Chapter timestamps cannot be negative: {item!r}")
        if not title:
            raise ValueError("Chapter title cannot be empty.")
        result.append(ChapterCandidate(source, edited, title))
    return tuple(sorted(result, key=lambda item: item.edited_seconds))


if __name__ == "__main__":
    sys.exit(main())
