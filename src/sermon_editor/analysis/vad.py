"""Replaceable VAD adapters with an explicit Silero CPU implementation."""

from __future__ import annotations

import json
import importlib.resources as importlib_resources
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from ..utils.intervals import Interval, union_intervals, valid_interval
from ..utils.paths import atomic_write_text


class AnalysisDependencyError(RuntimeError):
    """Raised when an explicitly requested analysis backend is unavailable."""


@dataclass(frozen=True)
class VADResult:
    intervals: tuple[Interval, ...]
    backend: str
    model_version: str
    sample_rate: int | None = None
    error: str | None = None
    source_audio_sha256: str | None = None
    config_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not str(self.backend).strip() or not str(self.model_version).strip():
            raise AnalysisDependencyError("VAD result is missing backend/model identity.")
        if self.sample_rate is not None and self.sample_rate < 1:
            raise AnalysisDependencyError("VAD result contains an invalid sample rate.")
        if any(not valid_interval(interval) for interval in self.intervals):
            raise AnalysisDependencyError("VAD result contains an invalid speech interval.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "VADResult":
        raw_intervals = value.get("intervals", [])
        if not isinstance(raw_intervals, (list, tuple)):
            raise AnalysisDependencyError("VAD cache intervals must be a list.")
        intervals: list[Interval] = []
        for item in raw_intervals:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise AnalysisDependencyError("VAD cache contains a malformed speech interval.")
            try:
                interval = (float(item[0]), float(item[1]))
            except (TypeError, ValueError, OverflowError) as exc:
                raise AnalysisDependencyError("VAD cache contains a non-numeric speech interval.") from exc
            if not valid_interval(interval):
                raise AnalysisDependencyError("VAD cache contains an invalid speech interval.")
            intervals.append(interval)
        return cls(
            intervals=tuple(intervals),
            backend=str(value.get("backend", "unknown")),
            model_version=str(value.get("model_version", "unknown")),
            sample_rate=int(value["sample_rate"]) if value.get("sample_rate") is not None else None,
            error=str(value["error"]) if value.get("error") else None,
            source_audio_sha256=(
                str(value["source_audio_sha256"]) if value.get("source_audio_sha256") else None
            ),
            config_fingerprint=(
                str(value["config_fingerprint"]) if value.get("config_fingerprint") else None
            ),
        )

    def save(self, path: str | Path) -> None:
        atomic_write_text(path, json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "VADResult":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise AnalysisDependencyError("VAD cache root must be an object.")
        return cls.from_dict(value)


class VADAdapter(Protocol):
    backend: str

    def run(self, audio_path: str | Path) -> VADResult:
        ...


@dataclass
class StaticVADAdapter:
    """Deterministic adapter for tests and imported user-owned VAD intervals."""

    intervals: tuple[Interval, ...]
    backend: str = "static-fixture"
    model_version: str = "fixture"

    def run(self, audio_path: str | Path) -> VADResult:
        return VADResult(
            intervals=tuple(union_intervals(self.intervals)),
            backend=self.backend,
            model_version=self.model_version,
        )


@dataclass
class SileroVADAdapter:
    """Silero VAD on CPU; no silent waveform-only fallback is performed."""

    device: str = "cpu"
    backend: str = "silero"
    model_version: str = "silero-runtime"

    def run(self, audio_path: str | Path) -> VADResult:
        if self.device != "cpu":
            raise AnalysisDependencyError("Silero VAD is configured for CPU in the initial pipeline.")
        try:
            from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnalysisDependencyError(
                "Silero VAD is not installed. Install the explicitly selected VAD extra before running analysis."
            ) from exc
        _local_silero_model_resource()

        path = Path(audio_path).resolve()
        if not path.is_file():
            raise AnalysisDependencyError(f"VAD audio does not exist: {path}")
        model = None
        try:
            model = load_silero_vad()
            audio, sample_rate = _read_pcm_wav_tensor(path, target_sample_rate=16_000)
            raw = get_speech_timestamps(
                audio,
                model,
                sampling_rate=sample_rate,
                return_seconds=True,
            )
        except Exception as exc:
            raise AnalysisDependencyError(f"Silero VAD execution failed: {type(exc).__name__}: {exc}") from exc
        finally:
            # The packaged JIT model is CPU-side, but releasing it after each
            # persisted stage keeps restart/batch memory bounded and avoids
            # retaining a library-owned model between projects.
            if model is not None:
                del model

        intervals = []
        for item in raw:
            if isinstance(item, dict) and "start" in item and "end" in item:
                intervals.append((float(item["start"]), float(item["end"])))
        return VADResult(
            intervals=tuple(union_intervals(intervals)),
            backend=self.backend,
            model_version=self.model_version,
            sample_rate=sample_rate,
        )


def _local_silero_model_resource() -> str:
    """Require the packaged Silero model before invoking the runtime loader.

    Current ``silero-vad`` wheels ship ``silero_vad.jit`` as a package
    resource. Checking that resource first prevents a future runtime or
    alternate installation from falling back to a network-backed loader.
    """

    try:
        resource = importlib_resources.files("silero_vad.data").joinpath("silero_vad.jit")
        if not resource.is_file():
            raise FileNotFoundError(str(resource))
        return str(resource)
    except (AttributeError, FileNotFoundError, ModuleNotFoundError, OSError, TypeError) as exc:
        raise AnalysisDependencyError(
            "Silero VAD local model resource is missing; automatic model downloads are disabled. "
            "Install a complete silero-vad package before running analysis."
        ) from exc


def _read_pcm_wav_tensor(path: Path, *, target_sample_rate: int) -> tuple[object, int]:
    """Read project PCM WAV directly, avoiding torchaudio/TorchCodec DLL coupling."""

    try:
        import torch
    except ImportError as exc:
        raise AnalysisDependencyError("PyTorch is required for Silero VAD.") from exc
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    if width != 2 or channels < 1 or sample_rate <= 0:
        raise AnalysisDependencyError("Silero VAD input must be PCM 16-bit WAV with valid metadata.")
    if len(frames) % 2:
        frames = frames[:-1]
    if not frames:
        tensor = torch.empty(0, dtype=torch.float32)
    else:
        # Avoid struct.unpack/list construction here. A ten-minute 48 kHz
        # recording otherwise creates hundreds of megabytes of temporary
        # Python integers before PyTorch receives the samples.
        writable_buffer = bytearray(frames)
        samples = torch.frombuffer(writable_buffer, dtype=torch.int16)
        if channels > 1:
            usable = samples[: samples.numel() - (samples.numel() % channels)]
            tensor = usable.reshape(-1, channels).to(torch.float32).mean(dim=1) / 32768.0
        else:
            tensor = samples.to(torch.float32) / 32768.0
    if sample_rate != target_sample_rate and tensor.numel() > 0:
        target_length = max(1, round(tensor.numel() * target_sample_rate / sample_rate))
        tensor = torch.nn.functional.interpolate(
            tensor.reshape(1, 1, -1),
            size=target_length,
            mode="linear",
            align_corners=False,
        ).reshape(-1)
        sample_rate = target_sample_rate
    return tensor, sample_rate
