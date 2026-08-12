"""Small, dependency-light application configuration layer.

The production configuration is YAML-shaped, but the core package does not
require PyYAML just to run diagnostics. YAML loading is therefore optional and
fails explicitly when a caller asks to load a file without the optional parser.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a configuration file cannot be loaded safely."""


@dataclass(frozen=True)
class HardwareConfig:
    prefer_gpu: bool = True
    expected_gpu_name_contains: str = "RTX 5060 Ti"
    require_cuda_compute_capability_major: int = 12
    gpu_heavy_jobs_concurrency: int = 1


SUPPORTED_NVENC_VIDEO_CODECS = ("h264_nvenc", "hevc_nvenc", "av1_nvenc")


@dataclass(frozen=True)
class MediaConfig:
    detect_vfr: bool = True
    create_cfr_preview_proxy_for_vfr: bool = True
    vfr_render_to_cfr: bool = True
    video_codec: str = "h264_nvenc"


@dataclass(frozen=True)
class WaveformConfig:
    sample_rate: int = 48_000
    hop_seconds: float = 0.010
    boundary_search_radius_seconds: float = 0.250
    boundary_quiet_energy_threshold: float = 0.040


@dataclass(frozen=True)
class ReviewConfig:
    context_before_seconds: float = 2.0
    context_after_seconds: float = 2.0
    playback_rates: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0)
    default_rate: float = 1.5
    default_mode: str = "REVIEW_ONLY"


@dataclass(frozen=True)
class ASRConfig:
    backend: str = "faster-whisper"
    model: str = "large-v3"
    language: str = "ko"
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 5
    chunk_seconds: float = 60.0
    word_timestamps: bool = True
    local_files_only: bool = True
    download_root: str | None = None


@dataclass(frozen=True)
class VADConfig:
    backend: str = "silero"
    device: str = "cpu"


@dataclass(frozen=True)
class AlignmentConfig:
    """Default WhisperX word alignment with a non-fatal ASR timestamp fallback."""

    enabled: bool = True
    backend: str = "whisperx"
    required: bool = False
    fallback_to_asr_timestamps: bool = True
    language: str = "ko"
    device: str = "cuda"
    model_dir: str | None = None
    # Optional isolated Python runtime for WhisperX when the main application
    # environment intentionally keeps a different torch/CUDA stack.
    python_path: str | None = None


@dataclass(frozen=True)
class BibleConfig:
    """Configured, local-only Bible corpora used during SRT export."""

    enabled: bool = True
    majesty_path: str | None = (
        r"C:\$Recycle.Bin\S-1-5-21-429523688-4144636077-866429366-1001\$RJ7XRTR\WorshipFlow_NoLicense\_internal\마제스티.bbl.mybible"
    )
    kjv_path: str | None = r"C:\Users\pohan\Desktop\Shared-3PC\성경 세 번역\KJV.SQLite3"
    include_version_label: bool = True
    deduplicate_references: bool = True
    strict_parallel_keys: bool = True


@dataclass(frozen=True)
class SEDConfig:
    backend: str = "panns"
    device: str = "cuda"
    checkpoint_path: str | None = None
    labels_path: str | None = None
    target_labels: tuple[str, ...] = ("Cough", "Throat clearing")
    # Calibrated review-discovery threshold. Scores below the separate high
    # confidence threshold remain REVIEW candidates and cannot AUTO_CUT.
    candidate_threshold: float = 0.20
    high_confidence_threshold: float = 0.85


@dataclass(frozen=True)
class DecisionConfig:
    pre_padding_seconds: float = 0.08
    post_padding_seconds: float = 0.12
    speech_guard_seconds: float = 0.10
    neighbor_merge_gap_seconds: float = 0.20
    max_auto_cut_seconds: float = 2.50
    auto_cut_max_speech_overlap_seconds: float = 0.0
    long_silence_enabled: bool = False
    filler_detection_enabled: bool = False
    retake_detection_enabled: bool = False
    transcript_event_auto_cut_enabled: bool = False


@dataclass(frozen=True)
class SilenceConfig:
    min_candidate_seconds: float = 2.5
    low_energy_threshold: float = 0.020
    preserve_before_seconds: float = 0.35
    preserve_after_seconds: float = 0.35


@dataclass(frozen=True)
class FillersConfig:
    default_korean_tokens: tuple[str, ...] = ("어", "음")
    custom_phrases: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetakeConfig:
    max_gap_seconds: float = 2.0
    similarity_threshold: float = 0.72


@dataclass(frozen=True)
class AppConfig:
    language: str = "ko"
    preserve_source: bool = True
    project_suffix: str = ".sermonedit"
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    media: MediaConfig = field(default_factory=MediaConfig)
    waveform: WaveformConfig = field(default_factory=WaveformConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    bible: BibleConfig = field(default_factory=BibleConfig)
    sed: SEDConfig = field(default_factory=SEDConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    silence: SilenceConfig = field(default_factory=SilenceConfig)
    fillers: FillersConfig = field(default_factory=FillersConfig)
    retake: RetakeConfig = field(default_factory=RetakeConfig)

    def __post_init__(self) -> None:
        _validate_config(self)


def default_config() -> AppConfig:
    """Return immutable defaults matching the v2 design policy."""

    return AppConfig()


def _coerce_bool(value: Any, fallback: bool, field_name: str) -> bool:
    """Parse boolean config values without Python's truthy-string trap."""

    candidate = fallback if value is None else value
    if isinstance(candidate, bool):
        return candidate
    if isinstance(candidate, int) and candidate in {0, 1}:
        return bool(candidate)
    if isinstance(candidate, str):
        normalized = candidate.strip().lower()
        if normalized in {"true", "yes", "on", "1"}:
            return True
        if normalized in {"false", "no", "off", "0"}:
            return False
    raise ConfigError(f"{field_name} must be a boolean value.")


def _validate_config(config: AppConfig) -> None:
    """Reject unsafe or internally unsupported configuration values early."""

    if not config.preserve_source:
        raise ConfigError("preserve_source must remain true; source media is always protected.")
    if not config.project_suffix or "/" in config.project_suffix or "\\" in config.project_suffix:
        raise ConfigError("project_suffix must be a non-empty simple suffix.")
    if config.hardware.gpu_heavy_jobs_concurrency < 1:
        raise ConfigError("hardware.gpu_heavy_jobs_concurrency must be at least 1.")
    if str(config.media.video_codec).strip().lower() not in SUPPORTED_NVENC_VIDEO_CODECS:
        raise ConfigError(
            "media.video_codec must be one of: " + ", ".join(SUPPORTED_NVENC_VIDEO_CODECS)
        )

    def finite(value: float, field_name: str, *, minimum: float | None = None) -> None:
        number = float(value)
        if not math.isfinite(number) or (minimum is not None and number < minimum):
            suffix = f" >= {minimum}" if minimum is not None else ""
            raise ConfigError(f"{field_name} must be finite{suffix}.")

    finite(config.waveform.sample_rate, "waveform.sample_rate", minimum=1)
    finite(config.waveform.hop_seconds, "waveform.hop_seconds", minimum=0.005)
    finite(config.waveform.boundary_search_radius_seconds, "waveform.boundary_search_radius_seconds", minimum=0)
    finite(config.waveform.boundary_quiet_energy_threshold, "waveform.boundary_quiet_energy_threshold", minimum=0)
    if not config.review.playback_rates:
        raise ConfigError("review.playback_rates cannot be empty.")
    for index, rate in enumerate(config.review.playback_rates):
        finite(rate, f"review.playback_rates[{index}]", minimum=0.01)
    finite(config.review.default_rate, "review.default_rate", minimum=0.01)
    if not any(abs(config.review.default_rate - rate) <= 1e-6 for rate in config.review.playback_rates):
        raise ConfigError("review.default_rate must be included in review.playback_rates.")
    if config.review.default_mode not in {"ALL", "CUT_CANDIDATES_ONLY", "REVIEW_ONLY", "KEPT_ONLY"}:
        raise ConfigError(f"Unsupported review.default_mode: {config.review.default_mode}")
    finite(config.review.context_before_seconds, "review.context_before_seconds", minimum=0)
    finite(config.review.context_after_seconds, "review.context_after_seconds", minimum=0)

    if not config.asr.model.strip() or not config.asr.language.strip():
        raise ConfigError("asr.model and asr.language must be non-empty.")
    if config.asr.backend.strip().lower() not in {"faster-whisper", "faster_whisper"}:
        raise ConfigError(f"Unsupported ASR backend: {config.asr.backend}")
    if config.asr.device.strip().lower() != "cuda":
        raise ConfigError("The current ASR implementation requires asr.device=cuda.")
    if not config.asr.word_timestamps:
        raise ConfigError("asr.word_timestamps must remain true for protected-speech safety.")
    if not config.asr.local_files_only:
        raise ConfigError("asr.local_files_only must remain true; automatic model downloads are disabled.")
    if config.asr.beam_size < 1:
        raise ConfigError("asr.beam_size must be at least 1.")
    finite(config.asr.chunk_seconds, "asr.chunk_seconds", minimum=30)
    if config.vad.backend.strip().lower() != "silero" or config.vad.device.strip().lower() != "cpu":
        raise ConfigError("The current VAD implementation requires vad.backend=silero and vad.device=cpu.")
    if not config.alignment.language.strip():
        raise ConfigError("alignment.language must be non-empty.")
    if not config.alignment.device.strip():
        raise ConfigError("alignment.device must be non-empty.")
    if config.alignment.backend.strip().lower() not in {"", "none", "identity", "off", "disabled", "whisperx"}:
        raise ConfigError(f"Unsupported alignment backend: {config.alignment.backend}")
    if config.sed.device.strip().lower() not in {"cpu", "cuda"}:
        raise ConfigError(f"Unsupported SED device: {config.sed.device}")
    if config.sed.backend.strip().lower() not in {"panns", "disabled", "none", "off"}:
        raise ConfigError(f"Unsupported SED backend: {config.sed.backend}")
    finite(config.sed.candidate_threshold, "sed.candidate_threshold", minimum=0)
    finite(config.sed.high_confidence_threshold, "sed.high_confidence_threshold", minimum=0)
    if config.sed.candidate_threshold > 1 or config.sed.high_confidence_threshold > 1:
        raise ConfigError("SED thresholds must be between 0 and 1.")
    if config.sed.high_confidence_threshold < config.sed.candidate_threshold:
        raise ConfigError("sed.high_confidence_threshold cannot be below candidate_threshold.")

    for name, value in (
        ("decision.pre_padding_seconds", config.decision.pre_padding_seconds),
        ("decision.post_padding_seconds", config.decision.post_padding_seconds),
        ("decision.speech_guard_seconds", config.decision.speech_guard_seconds),
        ("decision.neighbor_merge_gap_seconds", config.decision.neighbor_merge_gap_seconds),
    ):
        finite(value, name, minimum=0)
    finite(config.decision.max_auto_cut_seconds, "decision.max_auto_cut_seconds", minimum=0.000001)
    finite(
        config.decision.auto_cut_max_speech_overlap_seconds,
        "decision.auto_cut_max_speech_overlap_seconds",
        minimum=0,
    )
    if config.decision.auto_cut_max_speech_overlap_seconds != 0:
        raise ConfigError("decision.auto_cut_max_speech_overlap_seconds must remain 0 for speech safety.")
    finite(config.silence.min_candidate_seconds, "silence.min_candidate_seconds", minimum=0)
    finite(config.silence.low_energy_threshold, "silence.low_energy_threshold", minimum=0)
    finite(config.silence.preserve_before_seconds, "silence.preserve_before_seconds", minimum=0)
    finite(config.silence.preserve_after_seconds, "silence.preserve_after_seconds", minimum=0)
    finite(config.retake.max_gap_seconds, "retake.max_gap_seconds", minimum=0)
    finite(config.retake.similarity_threshold, "retake.similarity_threshold", minimum=0)
    if config.retake.similarity_threshold > 1:
        raise ConfigError("retake.similarity_threshold must be between 0 and 1.")


def config_as_dict(config: AppConfig | None = None) -> dict[str, Any]:
    """Return a JSON/YAML-friendly representation of the configuration."""

    value = config or default_config()
    return asdict(value)


def config_from_dict(raw: dict[str, Any]) -> AppConfig:
    """Rehydrate the JSON form stored in a `.sermonedit` project."""

    if not isinstance(raw, dict):
        raise ConfigError("Stored configuration must be an object.")
    defaults = default_config()
    hardware = raw.get("hardware") if isinstance(raw.get("hardware"), dict) else {}
    media = raw.get("media") if isinstance(raw.get("media"), dict) else {}
    waveform = raw.get("waveform") if isinstance(raw.get("waveform"), dict) else {}
    review = raw.get("review") if isinstance(raw.get("review"), dict) else {}
    asr = raw.get("asr") if isinstance(raw.get("asr"), dict) else {}
    vad = raw.get("vad") if isinstance(raw.get("vad"), dict) else {}
    alignment = raw.get("alignment") if isinstance(raw.get("alignment"), dict) else {}
    bible = raw.get("bible") if isinstance(raw.get("bible"), dict) else {}
    sed = raw.get("sed") if isinstance(raw.get("sed"), dict) else {}
    decision = raw.get("decision") if isinstance(raw.get("decision"), dict) else {}
    silence = raw.get("silence") if isinstance(raw.get("silence"), dict) else {}
    fillers = raw.get("fillers") if isinstance(raw.get("fillers"), dict) else {}
    retake = raw.get("retake") if isinstance(raw.get("retake"), dict) else {}

    def string_tuple(value: Any, fallback: tuple[str, ...], field_name: str) -> tuple[str, ...]:
        candidate = fallback if value is None else value
        if not isinstance(candidate, (list, tuple)) or not all(isinstance(item, str) for item in candidate):
            raise ConfigError(f"{field_name} must be a list of strings.")
        return tuple(item.strip() for item in candidate if item.strip())

    def number_tuple(value: Any, fallback: tuple[float, ...], field_name: str) -> tuple[float, ...]:
        candidate = fallback if value is None else value
        if not isinstance(candidate, (list, tuple)) or not all(isinstance(item, (int, float)) for item in candidate):
            raise ConfigError(f"{field_name} must be a list of numbers.")
        return tuple(float(item) for item in candidate)

    playback_rates = number_tuple(
        review.get("playback_rates"), defaults.review.playback_rates, "review.playback_rates"
    )
    target_labels = string_tuple(sed.get("target_labels"), defaults.sed.target_labels, "sed.target_labels")
    filler_tokens = string_tuple(
        fillers.get("default_korean_tokens"), defaults.fillers.default_korean_tokens, "fillers.default_korean_tokens"
    )
    custom_phrases = string_tuple(
        fillers.get("custom_phrases"), defaults.fillers.custom_phrases, "fillers.custom_phrases"
    )
    return AppConfig(
        language=str(raw.get("language", defaults.language)),
        preserve_source=_coerce_bool(raw.get("preserve_source"), defaults.preserve_source, "preserve_source"),
        project_suffix=str(raw.get("project_suffix", defaults.project_suffix)),
        hardware=HardwareConfig(
            prefer_gpu=_coerce_bool(hardware.get("prefer_gpu"), defaults.hardware.prefer_gpu, "hardware.prefer_gpu"),
            expected_gpu_name_contains=str(hardware.get("expected_gpu_name_contains", defaults.hardware.expected_gpu_name_contains)),
            require_cuda_compute_capability_major=int(hardware.get("require_cuda_compute_capability_major", defaults.hardware.require_cuda_compute_capability_major)),
            gpu_heavy_jobs_concurrency=int(hardware.get("gpu_heavy_jobs_concurrency", defaults.hardware.gpu_heavy_jobs_concurrency)),
        ),
        media=MediaConfig(
            detect_vfr=_coerce_bool(media.get("detect_vfr"), defaults.media.detect_vfr, "media.detect_vfr"),
            create_cfr_preview_proxy_for_vfr=_coerce_bool(
                media.get("create_cfr_preview_proxy_for_vfr"),
                defaults.media.create_cfr_preview_proxy_for_vfr,
                "media.create_cfr_preview_proxy_for_vfr",
            ),
            vfr_render_to_cfr=_coerce_bool(
                media.get("vfr_render_to_cfr"), defaults.media.vfr_render_to_cfr, "media.vfr_render_to_cfr"
            ),
            video_codec=str(media.get("video_codec", defaults.media.video_codec)).strip().lower(),
        ),
        waveform=WaveformConfig(
            sample_rate=int(waveform.get("sample_rate", defaults.waveform.sample_rate)),
            hop_seconds=float(waveform.get("hop_seconds", defaults.waveform.hop_seconds)),
            boundary_search_radius_seconds=float(waveform.get("boundary_search_radius_seconds", defaults.waveform.boundary_search_radius_seconds)),
            boundary_quiet_energy_threshold=float(
                waveform.get(
                    "boundary_quiet_energy_threshold",
                    defaults.waveform.boundary_quiet_energy_threshold,
                )
            ),
        ),
        review=ReviewConfig(
            context_before_seconds=float(review.get("context_before_seconds", defaults.review.context_before_seconds)),
            context_after_seconds=float(review.get("context_after_seconds", defaults.review.context_after_seconds)),
            playback_rates=playback_rates,
            default_rate=float(review.get("default_rate", defaults.review.default_rate)),
            default_mode=str(review.get("default_mode", defaults.review.default_mode)),
        ),
        asr=ASRConfig(
            backend=str(asr.get("backend", defaults.asr.backend)),
            model=str(asr.get("model", defaults.asr.model)),
            language=str(asr.get("language", defaults.asr.language)),
            device=str(asr.get("device", defaults.asr.device)),
            compute_type=str(asr.get("compute_type", defaults.asr.compute_type)),
            beam_size=int(asr.get("beam_size", defaults.asr.beam_size)),
            chunk_seconds=float(asr.get("chunk_seconds", defaults.asr.chunk_seconds)),
            word_timestamps=_coerce_bool(
                asr.get("word_timestamps"), defaults.asr.word_timestamps, "asr.word_timestamps"
            ),
            local_files_only=_coerce_bool(
                asr.get("local_files_only"), defaults.asr.local_files_only, "asr.local_files_only"
            ),
            download_root=str(asr["download_root"]) if asr.get("download_root") else None,
        ),
        vad=VADConfig(
            backend=str(vad.get("backend", defaults.vad.backend)),
            device=str(vad.get("device", defaults.vad.device)),
        ),
        alignment=AlignmentConfig(
            enabled=_coerce_bool(
                alignment.get("enabled"), defaults.alignment.enabled, "alignment.enabled"
            ),
            backend=str(alignment.get("backend", defaults.alignment.backend)),
            required=_coerce_bool(
                alignment.get("required"), defaults.alignment.required, "alignment.required"
            ),
            fallback_to_asr_timestamps=_coerce_bool(
                alignment.get("fallback_to_asr_timestamps"),
                defaults.alignment.fallback_to_asr_timestamps,
                "alignment.fallback_to_asr_timestamps",
            ),
            language=str(alignment.get("language", defaults.alignment.language)),
            device=str(alignment.get("device", defaults.alignment.device)),
            model_dir=str(alignment["model_dir"]) if alignment.get("model_dir") else None,
            python_path=str(alignment["python_path"]) if alignment.get("python_path") else None,
        ),
        bible=BibleConfig(
            enabled=_coerce_bool(bible.get("enabled"), defaults.bible.enabled, "bible.enabled"),
            majesty_path=str(bible["majesty_path"]) if bible.get("majesty_path") else None,
            kjv_path=str(bible["kjv_path"]) if bible.get("kjv_path") else None,
            include_version_label=_coerce_bool(
                bible.get("include_version_label"),
                defaults.bible.include_version_label,
                "bible.include_version_label",
            ),
            deduplicate_references=_coerce_bool(
                bible.get("deduplicate_references"),
                defaults.bible.deduplicate_references,
                "bible.deduplicate_references",
            ),
            strict_parallel_keys=_coerce_bool(
                bible.get("strict_parallel_keys"),
                defaults.bible.strict_parallel_keys,
                "bible.strict_parallel_keys",
            ),
        ),
        sed=SEDConfig(
            backend=str(sed.get("backend", defaults.sed.backend)),
            device=str(sed.get("device", defaults.sed.device)),
            checkpoint_path=str(sed["checkpoint_path"]) if sed.get("checkpoint_path") else None,
            labels_path=str(sed["labels_path"]) if sed.get("labels_path") else None,
            target_labels=target_labels,
            candidate_threshold=float(sed.get("candidate_threshold", defaults.sed.candidate_threshold)),
            high_confidence_threshold=float(sed.get("high_confidence_threshold", defaults.sed.high_confidence_threshold)),
        ),
        decision=DecisionConfig(
            pre_padding_seconds=float(decision.get("pre_padding_seconds", defaults.decision.pre_padding_seconds)),
            post_padding_seconds=float(decision.get("post_padding_seconds", defaults.decision.post_padding_seconds)),
            speech_guard_seconds=float(decision.get("speech_guard_seconds", defaults.decision.speech_guard_seconds)),
            neighbor_merge_gap_seconds=float(decision.get("neighbor_merge_gap_seconds", defaults.decision.neighbor_merge_gap_seconds)),
            max_auto_cut_seconds=float(decision.get("max_auto_cut_seconds", defaults.decision.max_auto_cut_seconds)),
            auto_cut_max_speech_overlap_seconds=float(decision.get("auto_cut_max_speech_overlap_seconds", defaults.decision.auto_cut_max_speech_overlap_seconds)),
            long_silence_enabled=_coerce_bool(
                decision.get("long_silence_enabled"),
                defaults.decision.long_silence_enabled,
                "decision.long_silence_enabled",
            ),
            filler_detection_enabled=_coerce_bool(
                decision.get("filler_detection_enabled"),
                defaults.decision.filler_detection_enabled,
                "decision.filler_detection_enabled",
            ),
            retake_detection_enabled=_coerce_bool(
                decision.get("retake_detection_enabled"),
                defaults.decision.retake_detection_enabled,
                "decision.retake_detection_enabled",
            ),
            transcript_event_auto_cut_enabled=_coerce_bool(
                decision.get("transcript_event_auto_cut_enabled"),
                defaults.decision.transcript_event_auto_cut_enabled,
                "decision.transcript_event_auto_cut_enabled",
            ),
        ),
        silence=SilenceConfig(
            min_candidate_seconds=float(silence.get("min_candidate_seconds", defaults.silence.min_candidate_seconds)),
            low_energy_threshold=float(
                silence.get("low_energy_threshold", defaults.silence.low_energy_threshold)
            ),
            preserve_before_seconds=float(silence.get("preserve_before_seconds", defaults.silence.preserve_before_seconds)),
            preserve_after_seconds=float(silence.get("preserve_after_seconds", defaults.silence.preserve_after_seconds)),
        ),
        fillers=FillersConfig(
            default_korean_tokens=filler_tokens,
            custom_phrases=custom_phrases,
        ),
        retake=RetakeConfig(
            max_gap_seconds=float(retake.get("max_gap_seconds", defaults.retake.max_gap_seconds)),
            similarity_threshold=float(retake.get("similarity_threshold", defaults.retake.similarity_threshold)),
        ),
    )


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load a YAML config when requested, otherwise return safe defaults.

    Only known configuration fields are applied. Unknown fields are ignored
    so the loader remains forward-compatible with the larger v2 example config.
    """

    if path is None:
        return default_config()

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file does not exist: {config_path}")

    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ConfigError(
            "Loading YAML requires the optional PyYAML package; install it explicitly."
        ) from exc

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read configuration: {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("The top-level configuration value must be a mapping.")

    app_raw = raw.get("app") if isinstance(raw.get("app"), dict) else {}
    hardware_raw = raw.get("hardware") if isinstance(raw.get("hardware"), dict) else {}
    media_raw = raw.get("media") if isinstance(raw.get("media"), dict) else {}
    waveform_raw = raw.get("waveform") if isinstance(raw.get("waveform"), dict) else {}
    review_raw = raw.get("review") if isinstance(raw.get("review"), dict) else {}
    asr_raw = raw.get("asr") if isinstance(raw.get("asr"), dict) else {}
    vad_raw = raw.get("vad") if isinstance(raw.get("vad"), dict) else {}
    alignment_raw = raw.get("alignment") if isinstance(raw.get("alignment"), dict) else {}
    bible_raw = raw.get("bible") if isinstance(raw.get("bible"), dict) else {}
    sed_raw = raw.get("sed") if isinstance(raw.get("sed"), dict) else {}
    decision_raw = raw.get("decision") if isinstance(raw.get("decision"), dict) else {}
    silence_raw = raw.get("silence") if isinstance(raw.get("silence"), dict) else {}
    fillers_raw = raw.get("fillers") if isinstance(raw.get("fillers"), dict) else {}
    retake_raw = raw.get("retake") if isinstance(raw.get("retake"), dict) else {}

    defaults = default_config()
    rates = review_raw.get("playback_rates", list(defaults.review.playback_rates))
    if not isinstance(rates, (list, tuple)) or not all(isinstance(x, (int, float)) for x in rates):
        raise ConfigError("review.playback_rates must be a list of numbers.")

    def string_tuple(value: Any, *, field_name: str) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
            raise ConfigError(f"{field_name} must be a list of strings.")
        return tuple(item.strip() for item in value if item.strip())

    target_labels = string_tuple(
        sed_raw.get("target_labels", defaults.sed.target_labels),
        field_name="sed.target_labels",
    )
    filler_tokens = string_tuple(
        fillers_raw.get("default_korean_tokens", defaults.fillers.default_korean_tokens),
        field_name="fillers.default_korean_tokens",
    )
    custom_phrases = string_tuple(
        fillers_raw.get("custom_phrases", defaults.fillers.custom_phrases),
        field_name="fillers.custom_phrases",
    )

    return AppConfig(
        language=str(app_raw.get("language", defaults.language)),
        preserve_source=_coerce_bool(app_raw.get("preserve_source"), defaults.preserve_source, "app.preserve_source"),
        project_suffix=str(app_raw.get("project_suffix", defaults.project_suffix)),
        hardware=HardwareConfig(
            prefer_gpu=_coerce_bool(hardware_raw.get("prefer_gpu"), defaults.hardware.prefer_gpu, "hardware.prefer_gpu"),
            expected_gpu_name_contains=str(
                hardware_raw.get(
                    "expected_gpu_name_contains", defaults.hardware.expected_gpu_name_contains
                )
            ),
            require_cuda_compute_capability_major=int(
                hardware_raw.get(
                    "require_cuda_compute_capability_major",
                    defaults.hardware.require_cuda_compute_capability_major,
                )
            ),
            gpu_heavy_jobs_concurrency=int(
                hardware_raw.get(
                    "gpu_heavy_jobs_concurrency",
                    defaults.hardware.gpu_heavy_jobs_concurrency,
                )
            ),
        ),
        media=MediaConfig(
            detect_vfr=_coerce_bool(media_raw.get("detect_vfr"), defaults.media.detect_vfr, "media.detect_vfr"),
            create_cfr_preview_proxy_for_vfr=_coerce_bool(
                media_raw.get("create_cfr_preview_proxy_for_vfr"),
                defaults.media.create_cfr_preview_proxy_for_vfr,
                "media.create_cfr_preview_proxy_for_vfr",
            ),
            vfr_render_to_cfr=_coerce_bool(
                media_raw.get("vfr_render_to_cfr"), defaults.media.vfr_render_to_cfr, "media.vfr_render_to_cfr"
            ),
            video_codec=str(media_raw.get("video_codec", defaults.media.video_codec)).strip().lower(),
        ),
        waveform=WaveformConfig(
            sample_rate=int(waveform_raw.get("sample_rate", defaults.waveform.sample_rate)),
            hop_seconds=float(waveform_raw.get("hop_seconds", defaults.waveform.hop_seconds)),
            boundary_search_radius_seconds=float(
                waveform_raw.get(
                    "boundary_search_radius_seconds",
                    defaults.waveform.boundary_search_radius_seconds,
                )
            ),
            boundary_quiet_energy_threshold=float(
                waveform_raw.get(
                    "boundary_quiet_energy_threshold",
                    defaults.waveform.boundary_quiet_energy_threshold,
                )
            ),
        ),
        review=ReviewConfig(
            context_before_seconds=float(
                review_raw.get(
                    "context_before_seconds", defaults.review.context_before_seconds
                )
            ),
            context_after_seconds=float(
                review_raw.get("context_after_seconds", defaults.review.context_after_seconds)
            ),
            playback_rates=tuple(float(x) for x in rates),
            default_rate=float(review_raw.get("default_rate", defaults.review.default_rate)),
            default_mode=str(review_raw.get("default_mode", defaults.review.default_mode)),
        ),
        asr=ASRConfig(
            backend=str(asr_raw.get("backend", defaults.asr.backend)),
            model=str(asr_raw.get("model", defaults.asr.model)),
            language=str(asr_raw.get("language", defaults.asr.language)),
            device=str(asr_raw.get("device", defaults.asr.device)),
            compute_type=str(asr_raw.get("compute_type", defaults.asr.compute_type)),
            beam_size=int(asr_raw.get("beam_size", defaults.asr.beam_size)),
            chunk_seconds=float(asr_raw.get("chunk_seconds", defaults.asr.chunk_seconds)),
            word_timestamps=_coerce_bool(
                asr_raw.get("word_timestamps"), defaults.asr.word_timestamps, "asr.word_timestamps"
            ),
            local_files_only=_coerce_bool(
                asr_raw.get("local_files_only"), defaults.asr.local_files_only, "asr.local_files_only"
            ),
            download_root=str(asr_raw["download_root"]) if asr_raw.get("download_root") else None,
        ),
        vad=VADConfig(
            backend=str(vad_raw.get("backend", defaults.vad.backend)),
            device=str(vad_raw.get("device", defaults.vad.device)),
        ),
        alignment=AlignmentConfig(
            enabled=_coerce_bool(
                alignment_raw.get("enabled"), defaults.alignment.enabled, "alignment.enabled"
            ),
            backend=str(alignment_raw.get("backend", defaults.alignment.backend)),
            required=_coerce_bool(
                alignment_raw.get("required"), defaults.alignment.required, "alignment.required"
            ),
            fallback_to_asr_timestamps=_coerce_bool(
                alignment_raw.get("fallback_to_asr_timestamps"),
                defaults.alignment.fallback_to_asr_timestamps,
                "alignment.fallback_to_asr_timestamps",
            ),
            language=str(alignment_raw.get("language", defaults.alignment.language)),
            device=str(alignment_raw.get("device", defaults.alignment.device)),
            model_dir=str(alignment_raw["model_dir"]) if alignment_raw.get("model_dir") else None,
            python_path=str(alignment_raw["python_path"]) if alignment_raw.get("python_path") else None,
        ),
        bible=BibleConfig(
            enabled=_coerce_bool(bible_raw.get("enabled"), defaults.bible.enabled, "bible.enabled"),
            majesty_path=str(bible_raw["majesty_path"]) if bible_raw.get("majesty_path") else None,
            kjv_path=str(bible_raw["kjv_path"]) if bible_raw.get("kjv_path") else None,
            include_version_label=_coerce_bool(
                bible_raw.get("include_version_label"),
                defaults.bible.include_version_label,
                "bible.include_version_label",
            ),
            deduplicate_references=_coerce_bool(
                bible_raw.get("deduplicate_references"),
                defaults.bible.deduplicate_references,
                "bible.deduplicate_references",
            ),
            strict_parallel_keys=_coerce_bool(
                bible_raw.get("strict_parallel_keys"),
                defaults.bible.strict_parallel_keys,
                "bible.strict_parallel_keys",
            ),
        ),
        sed=SEDConfig(
            backend=str(sed_raw.get("backend", defaults.sed.backend)),
            device=str(sed_raw.get("device", defaults.sed.device)),
            checkpoint_path=str(sed_raw["checkpoint_path"]) if sed_raw.get("checkpoint_path") else None,
            labels_path=str(sed_raw["labels_path"]) if sed_raw.get("labels_path") else None,
            target_labels=target_labels,
            candidate_threshold=float(
                sed_raw.get("candidate_threshold", defaults.sed.candidate_threshold)
            ),
            high_confidence_threshold=float(
                sed_raw.get("high_confidence_threshold", defaults.sed.high_confidence_threshold)
            ),
        ),
        decision=DecisionConfig(
            pre_padding_seconds=float(
                decision_raw.get("pre_padding_seconds", defaults.decision.pre_padding_seconds)
            ),
            post_padding_seconds=float(
                decision_raw.get("post_padding_seconds", defaults.decision.post_padding_seconds)
            ),
            speech_guard_seconds=float(
                decision_raw.get("speech_guard_seconds", defaults.decision.speech_guard_seconds)
            ),
            neighbor_merge_gap_seconds=float(
                decision_raw.get(
                    "neighbor_merge_gap_seconds", defaults.decision.neighbor_merge_gap_seconds
                )
            ),
            max_auto_cut_seconds=float(
                decision_raw.get("max_auto_cut_seconds", defaults.decision.max_auto_cut_seconds)
            ),
            auto_cut_max_speech_overlap_seconds=float(
                decision_raw.get(
                    "auto_cut_max_speech_overlap_seconds",
                    defaults.decision.auto_cut_max_speech_overlap_seconds,
                )
            ),
            long_silence_enabled=_coerce_bool(
                decision_raw.get("long_silence_enabled"),
                defaults.decision.long_silence_enabled,
                "decision.long_silence_enabled",
            ),
            filler_detection_enabled=_coerce_bool(
                decision_raw.get("filler_detection_enabled"),
                defaults.decision.filler_detection_enabled,
                "decision.filler_detection_enabled",
            ),
            retake_detection_enabled=_coerce_bool(
                decision_raw.get("retake_detection_enabled"),
                defaults.decision.retake_detection_enabled,
                "decision.retake_detection_enabled",
            ),
            transcript_event_auto_cut_enabled=_coerce_bool(
                decision_raw.get("transcript_event_auto_cut_enabled"),
                defaults.decision.transcript_event_auto_cut_enabled,
                "decision.transcript_event_auto_cut_enabled",
            ),
        ),
        silence=SilenceConfig(
            min_candidate_seconds=float(
                silence_raw.get("min_candidate_seconds", defaults.silence.min_candidate_seconds)
            ),
            low_energy_threshold=float(
                silence_raw.get("low_energy_threshold", defaults.silence.low_energy_threshold)
            ),
            preserve_before_seconds=float(
                silence_raw.get("preserve_before_seconds", defaults.silence.preserve_before_seconds)
            ),
            preserve_after_seconds=float(
                silence_raw.get("preserve_after_seconds", defaults.silence.preserve_after_seconds)
            ),
        ),
        fillers=FillersConfig(
            default_korean_tokens=filler_tokens,
            custom_phrases=custom_phrases,
        ),
        retake=RetakeConfig(
            max_gap_seconds=float(retake_raw.get("max_gap_seconds", defaults.retake.max_gap_seconds)),
            similarity_threshold=float(
                retake_raw.get("similarity_threshold", defaults.retake.similarity_threshold)
            ),
        ),
    )
