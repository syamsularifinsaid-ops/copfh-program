"""Resumable analysis pipeline from project audio to decision timeline."""

from __future__ import annotations

import json
import hashlib
import logging
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Any

from ..config import AppConfig, default_config
from ..decision.policy import CandidateEvent, DecisionEngine, DecisionPolicy, DecisionResult, UserState
from ..decision.protected_speech import build_protected_speech
from ..project.store import ProjectStore
from ..utils.paths import atomic_write_text, sha256_file
from .alignment import AlignmentResult, IdentityAlignmentAdapter, WhisperXAlignmentAdapter, alignment_fingerprint
from .asr import FasterWhisperASR, Transcript
from .fillers import detect_fillers, detect_repeated_phrases, detect_repeated_words
from .retakes import detect_false_starts_and_retakes
from .sed import (
    DisabledSEDAdapter,
    PannsSEDAdapter,
    SEDAdapter,
    SEDFrameScore,
    aggregate_sed_events,
)
from .silence import detect_long_silences
from .vad import AnalysisDependencyError, SileroVADAdapter, VADAdapter, VADResult
from .waveform import WaveformError, WaveformFeatures, build_and_save_waveform_cache


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalysisArtifacts:
    project: str
    audio_path: str
    waveform_path: str
    vad_path: str
    transcript_path: str
    sed_path: str
    timeline_path: str
    events: tuple[DecisionResult, ...]
    protected_speech: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "project": self.project,
            "audio_path": self.audio_path,
            "waveform_path": self.waveform_path,
            "vad_path": self.vad_path,
            "transcript_path": self.transcript_path,
            "sed_path": self.sed_path,
            "timeline_path": self.timeline_path,
            "protected_speech": [list(item) for item in self.protected_speech],
            "events": [event.to_dict() for event in self.events],
        }


class AnalysisCanceledError(RuntimeError):
    """Raised when a queued analysis is canceled between persisted stages."""


class AnalysisPipeline:
    """One GPU-heavy model at a time, with every stage persisted."""

    def __init__(
        self,
        *,
        vad: VADAdapter | None = None,
        asr: FasterWhisperASR | Any | None = None,
        sed: SEDAdapter | None = None,
        alignment: Any | None = None,
        decision_policy: DecisionPolicy | None = None,
        waveform_hop_seconds: float | None = None,
        config: AppConfig | None = None,
        cancel_event: Event | None = None,
    ):
        self.config = config or default_config()
        self.vad_config_fingerprint = _config_fingerprint(self.config.vad)
        self.asr_config_fingerprint = _config_fingerprint(self.config.asr)
        self.decision_config_fingerprint = _config_fingerprint(
            {
                "decision": asdict(self.config.decision),
                "silence": asdict(self.config.silence),
                "fillers": asdict(self.config.fillers),
                "retake": asdict(self.config.retake),
                "waveform": asdict(self.config.waveform),
                "waveform_hop_seconds": waveform_hop_seconds or self.config.waveform.hop_seconds,
            }
        )
        if vad is None:
            vad_backend = self.config.vad.backend.strip().lower()
            if vad_backend != "silero":
                raise ValueError(f"Unsupported VAD backend: {self.config.vad.backend}")
            self.vad = SileroVADAdapter(device=self.config.vad.device)
        else:
            self.vad = vad
        if asr is None:
            asr_backend = self.config.asr.backend.strip().lower()
            if asr_backend not in {"faster-whisper", "faster_whisper"}:
                raise ValueError(f"Unsupported ASR backend: {self.config.asr.backend}")
            self.asr = FasterWhisperASR(
                model=self.config.asr.model,
                language=self.config.asr.language,
                device=self.config.asr.device,
                compute_type=self.config.asr.compute_type,
                beam_size=self.config.asr.beam_size,
                chunk_seconds=self.config.asr.chunk_seconds,
                local_files_only=self.config.asr.local_files_only,
                download_root=self.config.asr.download_root,
            )
        else:
            self.asr = asr
        if sed is not None:
            self.sed = sed
        else:
            sed_backend = self.config.sed.backend.strip().lower()
            if sed_backend in {"none", "disabled", "off"}:
                self.sed = DisabledSEDAdapter()
            elif sed_backend == "panns":
                self.sed = PannsSEDAdapter(
                    device=self.config.sed.device,
                    checkpoint_path=self.config.sed.checkpoint_path,
                    labels_path=self.config.sed.labels_path,
                    target_labels=self.config.sed.target_labels,
                )
            else:
                raise ValueError(f"Unsupported SED backend: {self.config.sed.backend}")
        self.alignment_enabled = bool(self.config.alignment.enabled)
        self.alignment_required = bool(self.config.alignment.required)
        self.alignment_fallback_to_asr_timestamps = bool(
            self.config.alignment.fallback_to_asr_timestamps
        )
        self.alignment = alignment if alignment is not None else _alignment_from_config(self.config)
        self.alignment_config_fingerprint = _config_fingerprint(self.config.alignment)
        self.decision_engine = DecisionEngine(
            decision_policy
            or DecisionPolicy(
                candidate_threshold=self.config.sed.candidate_threshold,
                high_confidence_threshold=self.config.sed.high_confidence_threshold,
                max_auto_cut_seconds=self.config.decision.max_auto_cut_seconds,
                pre_padding_seconds=self.config.decision.pre_padding_seconds,
                post_padding_seconds=self.config.decision.post_padding_seconds,
                search_radius_seconds=self.config.waveform.boundary_search_radius_seconds,
                boundary_quiet_energy_threshold=self.config.waveform.boundary_quiet_energy_threshold,
            )
        )
        self.waveform_hop_seconds = waveform_hop_seconds or self.config.waveform.hop_seconds
        self.cancel_event = cancel_event

    def _check_canceled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise AnalysisCanceledError("Analysis canceled by the user.")

    def run(self, store: ProjectStore) -> AnalysisArtifacts:
        started = time.perf_counter()
        self._check_canceled()
        store.verify_source(strict=True)
        audio_path = store.cache_dir / "analysis.wav"
        if not audio_path.is_file():
            raise RuntimeError(
                f"Analysis audio is missing: {audio_path}. Run `sermon-editor extract-audio` first."
            )
        audio_sha256 = sha256_file(audio_path)
        waveform_path = store.analysis_dir / "waveform.json"
        waveform_cached = False
        if waveform_path.is_file():
            try:
                waveform = WaveformFeatures.load(waveform_path)
            except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError, WaveformError):
                waveform = build_and_save_waveform_cache(
                    audio_path, waveform_path, hop_seconds=self.waveform_hop_seconds
                )
            if (
                waveform.source_audio != str(audio_path.resolve())
                or waveform.source_sha256 != audio_sha256
                or abs(waveform.hop_seconds - self.waveform_hop_seconds) > 1e-6
            ):
                waveform = build_and_save_waveform_cache(
                    audio_path, waveform_path, hop_seconds=self.waveform_hop_seconds
                )
            else:
                waveform_cached = True
        else:
            waveform = build_and_save_waveform_cache(
                audio_path, waveform_path, hop_seconds=self.waveform_hop_seconds
            )
        store.record_stage(
            "waveform",
            {
                "path": str(waveform_path),
                "hop_seconds": waveform.hop_seconds,
                "frames": len(waveform.rms),
                "source_audio_sha256": waveform.source_sha256,
                "cached": waveform_cached,
            },
        )
        self._check_canceled()

        vad_path = store.analysis_dir / "vad.json"
        vad_result = _load_vad_cache(
            vad_path,
            expected_backend=getattr(self.vad, "backend", None),
            expected_model_version=getattr(self.vad, "model_version", None),
            expected_audio_sha256=audio_sha256,
            expected_config_fingerprint=self.vad_config_fingerprint,
        )
        if vad_result is None:
            vad_result = replace(
                self.vad.run(audio_path),
                source_audio_sha256=audio_sha256,
                config_fingerprint=self.vad_config_fingerprint,
            )
            vad_result.save(vad_path)
            store.record_stage(
                "vad",
                {
                    "path": str(vad_path),
                    "backend": vad_result.backend,
                    "config_fingerprint": self.vad_config_fingerprint,
                    "cached": False,
                },
            )
        else:
            store.record_stage(
                "vad",
                {
                    "path": str(vad_path),
                    "backend": vad_result.backend,
                    "config_fingerprint": self.vad_config_fingerprint,
                    "cached": True,
                },
            )
        self._check_canceled()

        transcript_path = store.analysis_dir / "transcript.json"
        transcript = _load_transcript_cache(
            transcript_path,
            expected_model=getattr(self.asr, "model", None),
            expected_backend=getattr(self.asr, "backend", None),
            expected_language=getattr(self.asr, "language", self.config.asr.language),
            expected_compute_type=getattr(self.asr, "compute_type", self.config.asr.compute_type),
            expected_audio_sha256=audio_sha256,
            expected_config_fingerprint=self.asr_config_fingerprint,
        )
        transcript_cached = transcript is not None
        if transcript is None:
            transcript = replace(
                self.asr.transcribe(audio_path),
                source_audio_sha256=audio_sha256,
                config_fingerprint=self.asr_config_fingerprint,
            )
        # Keep the faster-whisper result as an immutable audit/fallback stream
        # before any adapter is allowed to replace primary word timings.
        transcript_snapshot_added = transcript.asr_segments is None
        if transcript_snapshot_added:
            transcript = replace(transcript, asr_segments=transcript.segments)
        if not transcript_cached or transcript_snapshot_added:
            transcript.save(transcript_path)
        store.record_stage(
            "transcript",
            {
                "path": str(transcript_path),
                "backend": transcript.backend,
                "model": transcript.model,
                "config_fingerprint": self.asr_config_fingerprint,
                "cached": transcript_cached,
            },
        )
        self._check_canceled()

        expected_alignment_fingerprint = alignment_fingerprint(self.alignment)
        cached_alignment_artifact = _load_alignment_artifact(store.analysis_dir / "alignment.json")
        alignment_cached = _alignment_cache_is_current(
            transcript,
            cached_alignment_artifact,
            expected_fingerprint=expected_alignment_fingerprint,
            expected_audio_sha256=audio_sha256,
            expected_config_fingerprint=self.alignment_config_fingerprint,
        )
        if not alignment_cached:
            alignment_result = self.alignment.align(audio_path, transcript)
            transcript = replace(
                alignment_result.transcript,
                asr_segments=(
                    alignment_result.transcript.asr_segments
                    if alignment_result.transcript.asr_segments is not None
                    else transcript.asr_segments
                ),
                alignment_fingerprint=(
                    alignment_result.transcript.alignment_fingerprint
                    or expected_alignment_fingerprint
                ),
                alignment_model_version=(
                    alignment_result.model_version
                    if alignment_result.model_version is not None
                    else alignment_result.transcript.alignment_model_version
                ),
                alignment_confidence=(
                    alignment_result.confidence
                    if alignment_result.confidence is not None
                    else alignment_result.transcript.alignment_confidence
                ),
            )
            transcript.save(transcript_path)
            if alignment_result.status in {"PASS", "PARTIAL"}:
                LOGGER.info(
                    "WhisperX alignment %s: confidence=%s model=%s",
                    alignment_result.status,
                    alignment_result.confidence,
                    alignment_result.model_version,
                )
            elif self.alignment_required or not self.alignment_fallback_to_asr_timestamps:
                raise AnalysisDependencyError(
                    "Alignment failed and the configured policy disallows the faster-whisper timestamp fallback: "
                    f"{alignment_result.error or alignment_result.status}"
                )
            elif self.alignment_enabled and str(self.config.alignment.backend).strip().lower() == "whisperx":
                LOGGER.warning(
                    "WhisperX alignment fallback to faster-whisper timestamps: %s",
                    alignment_result.error or alignment_result.status,
                )
        else:
            alignment_result = None
        alignment_value = _alignment_artifact_value(
            alignment_result=alignment_result,
            cached_artifact=cached_alignment_artifact,
            transcript=transcript,
            source_audio_sha256=audio_sha256,
            alignment_fingerprint=expected_alignment_fingerprint,
            alignment_config_fingerprint=self.alignment_config_fingerprint,
            requested_backend=str(self.config.alignment.backend),
            enabled=self.alignment_enabled,
            required=self.alignment_required,
            fallback_to_asr_timestamps=self.alignment_fallback_to_asr_timestamps,
        )
        store.record_stage(
            "alignment",
            {
                "status": alignment_value["status"],
                "backend": alignment_value["backend"],
                "model_version": alignment_value["model_version"],
                "confidence": alignment_value["confidence"],
                "fallback_used": alignment_value["fallback_used"],
                "error": alignment_value["error"],
                "cached": alignment_result is None,
            },
        )
        protected = build_protected_speech(
            vad_result.intervals,
            transcript.words,
            guard_seconds=self.config.decision.speech_guard_seconds,
        )
        alignment_path = store.analysis_dir / "alignment.json"
        atomic_write_text(
            alignment_path,
            json.dumps(alignment_value, ensure_ascii=False, indent=2)
            + "\n",
        )
        _append_alignment_log(store, alignment_value)
        store.record_stage("alignment_artifact", {"path": str(alignment_path)})
        aligned_word_source = alignment_value["status"] in {"PASS", "PARTIAL"}
        protected_speech_sources = [
            "vad",
            "whisperx_aligned_word_intervals"
            if aligned_word_source
            else "faster_whisper_asr_word_intervals",
        ]
        self._check_canceled()

        sed_path = store.analysis_dir / "sed_events.json"
        expected_sed_detector = getattr(self.sed, "detector", None)
        expected_sed_fingerprint = _adapter_cache_fingerprint(self.sed)
        frame_scores = _load_sed_frame_cache(
            sed_path,
            expected_detector=expected_sed_detector,
            expected_audio_sha256=audio_sha256,
            expected_fingerprint=expected_sed_fingerprint,
        )
        sed_cached = frame_scores is not None
        if frame_scores is None:
            frame_scores = self.sed.detect(audio_path)
        sed_events = aggregate_sed_events(
            frame_scores,
            candidate_threshold=self.config.sed.candidate_threshold,
            merge_gap_seconds=self.config.decision.neighbor_merge_gap_seconds,
            protected_intervals=protected,
        )
        atomic_write_text(
            sed_path,
            json.dumps(
                {
                    "backend": frame_scores[0].detector if frame_scores else "none",
                    "detector": getattr(self.sed, "detector", "unknown") if not frame_scores else frame_scores[0].detector,
                    "model_version": frame_scores[0].model_version if frame_scores else "none",
                    "source_audio_sha256": audio_sha256,
                    "adapter_fingerprint": expected_sed_fingerprint,
                    "frames": [asdict(frame) for frame in frame_scores],
                    "events": [event.to_dict() for event in sed_events],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        store.record_stage("sed", {"path": str(sed_path), "events": len(sed_events), "cached": sed_cached})
        self._check_canceled()

        candidate_events = [CandidateEvent.from_sound_event(event) for event in sed_events]
        transcript_candidates: list[object] = []
        if self.config.decision.long_silence_enabled:
            from .waveform import low_energy_intervals

            silence_candidates = detect_long_silences(
                low_energy_intervals(
                    waveform,
                    threshold=self.config.silence.low_energy_threshold,
                    minimum_seconds=self.config.silence.min_candidate_seconds,
                ),
                vad_result.intervals,
                minimum_seconds=self.config.silence.min_candidate_seconds,
                preserve_before_seconds=self.config.silence.preserve_before_seconds,
                preserve_after_seconds=self.config.silence.preserve_after_seconds,
            )
            candidate_events.extend(
                CandidateEvent.create(
                    candidate.type,
                    candidate.raw_start,
                    candidate.raw_end,
                    candidate.confidence,
                    detector=candidate.detector,
                    model_version=candidate.model_version,
                )
                for candidate in silence_candidates
            )
        if self.config.decision.filler_detection_enabled:
            transcript_candidates = [
                *detect_fillers(
                    transcript.words,
                    tokens=self.config.fillers.default_korean_tokens,
                    custom_phrases=self.config.fillers.custom_phrases,
                ),
                *detect_repeated_words(transcript.words),
                *detect_repeated_phrases(transcript.words),
            ]
            candidate_events.extend(
                CandidateEvent.create(
                    candidate.type,
                    candidate.raw_start,
                    candidate.raw_end,
                    candidate.confidence,
                    detector=candidate.detector,
                    model_version=candidate.model_version,
                    metadata={"text": candidate.text},
                )
                for candidate in transcript_candidates
            )
        if self.config.decision.retake_detection_enabled:
            retake_candidates = detect_false_starts_and_retakes(
                transcript.segments,
                max_gap_seconds=self.config.retake.max_gap_seconds,
                similarity_threshold=self.config.retake.similarity_threshold,
            )
            transcript_candidates.extend(retake_candidates)
            candidate_events.extend(
                CandidateEvent.create(
                    candidate.type,
                    candidate.raw_start,
                    candidate.raw_end,
                    candidate.confidence,
                    detector=candidate.detector,
                    model_version=candidate.model_version,
                    metadata={"text": candidate.text},
                )
                for candidate in retake_candidates
            )

        self._check_canceled()

        transcript_events_path = store.analysis_dir / "transcript_events.json"
        atomic_write_text(
            transcript_events_path,
            json.dumps(
                [asdict(candidate) for candidate in transcript_candidates],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        store.record_stage(
            "transcript_events",
            {"path": str(transcript_events_path), "events": len(transcript_candidates)},
        )

        decisions = tuple(
            self.decision_engine.evaluate(
                event,
                waveform=waveform,
                protected_speech=protected,
            )
            for event in candidate_events
        )
        decisions = _preserve_user_states(store.analysis_dir / "timeline.json", decisions)
        timeline_path = store.analysis_dir / "timeline.json"
        timeline = {
            "format_version": 1,
            "source_timeline": True,
            "config_fingerprints": {
                "vad": self.vad_config_fingerprint,
                "asr": self.asr_config_fingerprint,
                "alignment": alignment_fingerprint(self.alignment),
                "sed": expected_sed_fingerprint,
                "decision": self.decision_config_fingerprint,
            },
            "protected_speech": [list(item) for item in protected],
            "protected_speech_sources": protected_speech_sources,
            "boundary_authority": "waveform_boundary_engine",
            "events": [event.to_dict() for event in decisions],
            "automatic_cuts": [
                list(interval) for result in decisions if (interval := result.effective_interval) is not None
            ],
        }
        atomic_write_text(timeline_path, json.dumps(timeline, ensure_ascii=False, indent=2) + "\n")
        store.record_stage("timeline", {"path": str(timeline_path), "events": len(decisions)})
        elapsed_seconds = max(0.0, time.perf_counter() - started)
        store.record_stage(
            "analysis",
            {
                "path": str(timeline_path),
                "elapsed_seconds": elapsed_seconds,
                "audio_duration_seconds": waveform.duration_seconds,
                "source_audio_sha256": audio_sha256,
                "realtime_factor": waveform.duration_seconds / elapsed_seconds if elapsed_seconds else None,
            },
        )
        return AnalysisArtifacts(
            project=str(store.directory),
            audio_path=str(audio_path),
            waveform_path=str(waveform_path),
            vad_path=str(vad_path),
            transcript_path=str(transcript_path),
            sed_path=str(sed_path),
            timeline_path=str(timeline_path),
            events=decisions,
            protected_speech=tuple(protected),
        )


def _load_alignment_artifact(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _append_alignment_log(store: ProjectStore, alignment_value: dict[str, object]) -> None:
    """Persist a concise alignment audit line without making logging a gate.

    ``analysis/alignment.json`` is the current machine-readable artifact.  The
    JSONL log gives the UI/CLI fallback warning a durable project-side history
    while keeping a malformed or locked log from stopping a safe analysis.
    """

    path = store.logs_dir / "alignment.log"
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": alignment_value.get("status"),
        "backend": alignment_value.get("backend"),
        "requested_backend": alignment_value.get("requested_backend"),
        "model_version": alignment_value.get("model_version"),
        "confidence": alignment_value.get("confidence"),
        "fallback_used": alignment_value.get("fallback_used"),
        "word_timestamp_source": alignment_value.get("word_timestamp_source"),
        "error": alignment_value.get("error"),
    }
    try:
        previous = path.read_text(encoding="utf-8") if path.is_file() else ""
        atomic_write_text(path, previous + json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        LOGGER.warning("Could not persist alignment audit log %s: %s", path, exc)


def _alignment_cache_is_current(
    transcript: Transcript,
    artifact: dict[str, Any] | None,
    *,
    expected_fingerprint: str,
    expected_audio_sha256: str,
    expected_config_fingerprint: str,
) -> bool:
    """Accept only alignment caches tied to this adapter/config/audio."""

    if transcript.alignment_status in {"", "UNALIGNED"}:
        return False
    if transcript.alignment_fingerprint != expected_fingerprint:
        return False
    if artifact is None:
        return False
    if artifact.get("fingerprint") != expected_fingerprint:
        return False
    if artifact.get("source_audio_sha256") != expected_audio_sha256:
        return False
    if artifact.get("alignment_config_fingerprint") != expected_config_fingerprint:
        return False
    # A non-fatal WhisperX fallback is a runtime observation, not a successful
    # alignment result.  Do not make it sticky: the package/model may have been
    # provisioned since the previous run.  VAD/ASR/SED caches remain reusable,
    # so retrying this lightweight stage does not repeat the heavyweight work.
    if (
        str(artifact.get("requested_backend", "")).strip().lower() == "whisperx"
        and bool(artifact.get("fallback_used"))
    ):
        return False
    return True


def _alignment_artifact_value(
    *,
    alignment_result: AlignmentResult | None,
    transcript: Transcript,
    source_audio_sha256: str,
    alignment_fingerprint: str,
    alignment_config_fingerprint: str,
    requested_backend: str,
    enabled: bool,
    required: bool,
    fallback_to_asr_timestamps: bool,
    cached_artifact: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Create the auditable alignment stage record used by CLI and UI."""

    if alignment_result is not None:
        status: object = alignment_result.status
        backend: object = alignment_result.backend or transcript.alignment_backend
        model_version: object = alignment_result.model_version or transcript.alignment_model_version
        confidence: object = (
            alignment_result.confidence
            if alignment_result.confidence is not None
            else transcript.alignment_confidence
        )
        error: object = alignment_result.error
    elif cached_artifact is not None:
        status = cached_artifact.get("status", transcript.alignment_status)
        backend = cached_artifact.get("backend", transcript.alignment_backend)
        model_version = cached_artifact.get(
            "model_version", transcript.alignment_model_version
        )
        confidence = cached_artifact.get("confidence", transcript.alignment_confidence)
        error = cached_artifact.get("error")
    else:
        status = transcript.alignment_status
        backend = transcript.alignment_backend
        model_version = transcript.alignment_model_version
        confidence = transcript.alignment_confidence
        error = None
    aligned = str(status) in {"PASS", "PARTIAL"}
    fallback_used = bool(
        cached_artifact.get("fallback_used")
        if alignment_result is None and cached_artifact is not None and "fallback_used" in cached_artifact
        else enabled and requested_backend.strip().lower() == "whisperx" and not aligned
    )
    return {
        "schema_version": 2,
        "requested_backend": requested_backend,
        "enabled": enabled,
        "required": required,
        "fallback_to_asr_timestamps": fallback_to_asr_timestamps,
        "status": status,
        "backend": backend,
        "model_version": model_version,
        "confidence": confidence,
        "fingerprint": transcript.alignment_fingerprint or alignment_fingerprint,
        "alignment_config_fingerprint": alignment_config_fingerprint,
        "source_audio_sha256": source_audio_sha256,
        "error": error,
        "fallback_used": fallback_used,
        "word_timestamp_source": "whisperx" if aligned else "faster-whisper",
        "protected_speech_word_intervals": (
            "whisperx_aligned_word_intervals" if aligned else "faster_whisper_asr_word_intervals"
        ),
        "boundary_authority": "waveform_boundary_engine",
    }


def _load_vad_cache(
    path: Path,
    *,
    expected_backend: str | None = None,
    expected_model_version: str | None = None,
    expected_audio_sha256: str | None = None,
    expected_config_fingerprint: str | None = None,
) -> VADResult | None:
    if not path.is_file():
        return None
    try:
        result = VADResult.load(path)
        if expected_backend and result.backend != expected_backend:
            return None
        if expected_model_version and result.model_version != expected_model_version:
            return None
        if expected_audio_sha256 and result.source_audio_sha256 != expected_audio_sha256:
            return None
        if expected_config_fingerprint and result.config_fingerprint != expected_config_fingerprint:
            return None
        return result
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError, AnalysisDependencyError):
        return None


def _load_transcript_cache(
    path: Path,
    *,
    expected_model: str | None = None,
    expected_backend: str | None = None,
    expected_language: str | None = None,
    expected_compute_type: str | None = None,
    expected_audio_sha256: str | None = None,
    expected_config_fingerprint: str | None = None,
) -> Transcript | None:
    if not path.is_file():
        return None
    try:
        result = Transcript.load(path)
        if expected_model and result.model != expected_model:
            return None
        if expected_backend and result.backend != expected_backend:
            return None
        if expected_language and result.language != expected_language:
            return None
        if expected_compute_type and result.compute_type != expected_compute_type:
            return None
        if expected_audio_sha256 and result.source_audio_sha256 != expected_audio_sha256:
            return None
        if expected_config_fingerprint and result.config_fingerprint != expected_config_fingerprint:
            return None
        return result
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
        return None


def _load_sed_frame_cache(
    path: Path,
    *,
    expected_detector: str | None = None,
    expected_audio_sha256: str | None = None,
    expected_fingerprint: str | None = None,
) -> tuple[SEDFrameScore, ...] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        raw_frames = value.get("frames", []) if isinstance(value, dict) else []
        if not isinstance(raw_frames, list):
            return None
        cached_detector = str(value.get("detector", value.get("backend", ""))) if isinstance(value, dict) else ""
        if expected_detector and cached_detector:
            compatible = cached_detector == expected_detector or (
                expected_detector == "disabled" and cached_detector == "none"
            )
            if not compatible:
                return None
        if expected_audio_sha256 and value.get("source_audio_sha256") != expected_audio_sha256:
            return None
        if expected_fingerprint and value.get("adapter_fingerprint") != expected_fingerprint:
            return None
        return tuple(
            SEDFrameScore(
                label=str(item["label"]),
                start=float(item["start"]),
                end=float(item["end"]),
                score=float(item["score"]),
                detector=str(item.get("detector", "cached-sed")),
                model_version=str(item.get("model_version", "cached")),
            )
            for item in raw_frames
            if isinstance(item, dict)
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
        return None


def _adapter_cache_fingerprint(adapter: object) -> str | None:
    method = getattr(adapter, "cache_fingerprint", None)
    if not callable(method):
        return None
    try:
        return str(method())
    except (OSError, TypeError, ValueError):
        return None


def _config_fingerprint(value: object) -> str:
    """Hash a dataclass/config fragment for stage-specific cache validity."""

    payload = json.dumps(asdict(value) if hasattr(value, "__dataclass_fields__") else value,
                         ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _alignment_from_config(config: AppConfig) -> object:
    backend = str(config.alignment.backend).strip().lower()
    if not config.alignment.enabled or backend in {"", "none", "identity", "off", "disabled"}:
        return IdentityAlignmentAdapter()
    if backend == "whisperx":
        return WhisperXAlignmentAdapter(
            language=config.alignment.language,
            device=config.alignment.device,
            model_dir=config.alignment.model_dir,
            python_path=config.alignment.python_path,
        )
    raise ValueError(f"Unsupported alignment backend: {config.alignment.backend}")


def _preserve_user_states(path: Path, decisions: tuple[DecisionResult, ...]) -> tuple[DecisionResult, ...]:
    """Keep explicit review actions when a cached analysis is re-run."""

    if not path.is_file():
        return decisions
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        raw_events = value.get("events", []) if isinstance(value, dict) else []
        previous: dict[str, str] = {}
        for raw in raw_events:
            if not isinstance(raw, dict):
                continue
            nested = raw.get("event") if isinstance(raw.get("event"), dict) else raw
            event_id = nested.get("id")
            state = nested.get("user_state")
            if event_id and state in {item.value for item in UserState}:
                previous[str(event_id)] = str(state)
        return tuple(
            result.with_user_state(UserState(previous[result.event.id]))
            if result.event.id in previous
            else result
            for result in decisions
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
        return decisions
