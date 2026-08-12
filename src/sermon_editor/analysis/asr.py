"""faster-whisper ASR adapter with cached Korean word timestamps."""

from __future__ import annotations

import json
import gc
import math
import os
import subprocess
import sys
import tempfile
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..utils.paths import atomic_write_text
from .vad import AnalysisDependencyError


@dataclass(frozen=True)
class TranscriptWord:
    text: str
    start: float
    end: float
    probability: float | None = None
    speaker: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start: float
    end: float
    words: tuple[TranscriptWord, ...] = ()
    id: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "words": [word.to_dict() for word in self.words],
            "id": self.id,
        }


def _transcript_segments(value: object) -> tuple[TranscriptSegment, ...]:
    """Parse a segment list while dropping malformed timestamps safely."""

    if not isinstance(value, (list, tuple)):
        return ()
    segments: list[TranscriptSegment] = []
    for raw_segment in value:
        if not isinstance(raw_segment, dict):
            continue
        try:
            segment_start = float(raw_segment["start"])
            segment_end = float(raw_segment["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(segment_start) or not math.isfinite(segment_end) or segment_end <= segment_start:
            continue
        raw_words = raw_segment.get("words", [])
        if not isinstance(raw_words, (list, tuple)):
            raw_words = []
        words = tuple(
            word
            for raw_word in raw_words
            for word in _valid_transcript_word(raw_word)
        )
        segment_id = None
        if raw_segment.get("id") is not None:
            try:
                segment_id = int(raw_segment["id"])
            except (TypeError, ValueError, OverflowError):
                segment_id = None
        segments.append(
            TranscriptSegment(
                text=str(raw_segment.get("text", "")),
                start=segment_start,
                end=segment_end,
                words=words,
                id=segment_id,
            )
        )
    return tuple(segments)


@dataclass(frozen=True)
class Transcript:
    segments: tuple[TranscriptSegment, ...]
    language: str
    backend: str
    model: str
    compute_type: str
    device: str
    model_version: str | None = None
    alignment_status: str = "UNALIGNED"
    alignment_backend: str | None = None
    alignment_fingerprint: str | None = None
    source_audio_sha256: str | None = None
    config_fingerprint: str | None = None
    # The original faster-whisper timing stream is retained even after
    # ``segments`` is replaced by WhisperX-aligned timing.
    asr_segments: tuple[TranscriptSegment, ...] | None = None
    alignment_model_version: str | None = None
    alignment_confidence: float | None = None

    @property
    def words(self) -> tuple[TranscriptWord, ...]:
        return tuple(word for segment in self.segments for word in segment.words)

    @property
    def asr_words(self) -> tuple[TranscriptWord, ...]:
        source = self.asr_segments if self.asr_segments is not None else self.segments
        return tuple(word for segment in source for word in segment.words)

    def to_dict(self) -> dict[str, object]:
        return {
            "segments": [segment.to_dict() for segment in self.segments],
            "language": self.language,
            "backend": self.backend,
            "model": self.model,
            "compute_type": self.compute_type,
            "device": self.device,
            "model_version": self.model_version,
            "alignment_status": self.alignment_status,
            "alignment_backend": self.alignment_backend,
            "alignment_fingerprint": self.alignment_fingerprint,
            "source_audio_sha256": self.source_audio_sha256,
            "config_fingerprint": self.config_fingerprint,
            "asr_segments": [
                segment.to_dict()
                for segment in (self.asr_segments if self.asr_segments is not None else self.segments)
            ],
            "alignment_model_version": self.alignment_model_version,
            "alignment_confidence": self.alignment_confidence,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Transcript":
        segments = _transcript_segments(value.get("segments", []))
        raw_asr_segments = value.get("asr_segments")
        asr_segments = _transcript_segments(raw_asr_segments)
        # Legacy transcript caches predate the preserved ASR snapshot. They
        # remain readable; new alignment runs always write the snapshot.
        if not isinstance(raw_asr_segments, (list, tuple)):
            asr_segments = segments
        raw_confidence = value.get("alignment_confidence")
        confidence: float | None = None
        if raw_confidence is not None:
            try:
                candidate = float(raw_confidence)
                if math.isfinite(candidate) and 0.0 <= candidate <= 1.0:
                    confidence = candidate
            except (TypeError, ValueError, OverflowError):
                confidence = None
        return cls(
            segments=segments,
            language=str(value.get("language", "ko")),
            backend=str(value.get("backend", "unknown")),
            model=str(value.get("model", "unknown")),
            compute_type=str(value.get("compute_type", "unknown")),
            device=str(value.get("device", "unknown")),
            model_version=str(value["model_version"]) if value.get("model_version") else None,
            alignment_status=str(value.get("alignment_status", "UNALIGNED")),
            alignment_backend=str(value["alignment_backend"]) if value.get("alignment_backend") else None,
            alignment_fingerprint=(
                str(value["alignment_fingerprint"]) if value.get("alignment_fingerprint") else None
            ),
            source_audio_sha256=(
                str(value["source_audio_sha256"]) if value.get("source_audio_sha256") else None
            ),
            config_fingerprint=(
                str(value["config_fingerprint"]) if value.get("config_fingerprint") else None
            ),
            asr_segments=asr_segments,
            alignment_model_version=(
                str(value["alignment_model_version"])
                if value.get("alignment_model_version")
                else None
            ),
            alignment_confidence=confidence,
        )

    def save(self, path: str | Path) -> None:
        atomic_write_text(path, json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Transcript":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise AnalysisDependencyError("Transcript cache root must be an object.")
        return cls.from_dict(value)


@dataclass
class FasterWhisperASR:
    model: str = "large-v3"
    language: str = "ko"
    device: str = "cuda"
    compute_type: str = "float16"
    beam_size: int = 5
    chunk_seconds: float = 60.0
    isolate_long_recordings: bool = True
    local_files_only: bool = True
    download_root: str | None = None
    backend: str = "faster-whisper"

    def _check_gpu(self) -> None:
        if self.device != "cuda":
            raise AnalysisDependencyError(
                "CPU ASR is not selected implicitly. Configure an explicit CPU ASR adapter if desired."
            )
        try:
            import ctranslate2  # type: ignore[import-not-found]

            count = int(ctranslate2.get_cuda_device_count())
        except Exception as exc:
            raise AnalysisDependencyError(f"CTranslate2 CUDA inspection failed: {exc}") from exc
        if count < 1:
            raise AnalysisDependencyError("CTranslate2 reports no CUDA device for the configured GPU ASR.")

    def transcribe(self, audio_path: str | Path) -> Transcript:
        if not self.local_files_only:
            raise AnalysisDependencyError(
                "Automatic ASR model downloads are disabled. Place the selected model in the local cache "
                "and keep asr.local_files_only=true."
            )
        self._check_gpu()
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            from faster_whisper.utils import download_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AnalysisDependencyError("faster-whisper is not installed.") from exc
        path = Path(audio_path).resolve()
        if not path.is_file():
            raise AnalysisDependencyError(f"ASR audio does not exist: {path}")
        model_path = _resolve_local_whisper_model(
            self.model,
            download_root=self.download_root,
            download_model=download_model,
        )
        chunk_count = _pcm_chunk_count(path, chunk_seconds=self.chunk_seconds)
        if self.isolate_long_recordings and chunk_count > 1:
            return _transcribe_in_isolated_workers(
                self,
                path,
                model_path=model_path,
            )
        model = None
        info = None
        try:
            model = WhisperModel(
                str(model_path),
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=self.local_files_only,
                download_root=self.download_root,
            )
            converted: list[TranscriptSegment] = []
            for offset_seconds, chunk_path in _iter_pcm_chunks(
                path,
                chunk_seconds=self.chunk_seconds,
            ):
                segments, info = model.transcribe(
                    str(chunk_path),
                    language=self.language,
                    beam_size=self.beam_size,
                    word_timestamps=True,
                    vad_filter=False,
                )
                try:
                    for segment in segments:
                        segment_start = float(segment.start) + offset_seconds
                        segment_end = float(segment.end) + offset_seconds
                        if (
                            not math.isfinite(segment_start)
                            or not math.isfinite(segment_end)
                            or not 0 <= segment_start < segment_end
                        ):
                            continue
                        words: list[TranscriptWord] = []
                        for word in getattr(segment, "words", ()) or ():
                            if word.start is None or word.end is None:
                                continue
                            start = float(word.start) + offset_seconds
                            end = float(word.end) + offset_seconds
                            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                                continue
                            probability = (
                                float(word.probability) if word.probability is not None else None
                            )
                            if probability is not None and not math.isfinite(probability):
                                probability = None
                            words.append(
                                TranscriptWord(
                                    text=str(word.word),
                                    start=start,
                                    end=end,
                                    probability=probability,
                                )
                            )
                        converted.append(
                            TranscriptSegment(
                                text=str(segment.text),
                                start=segment_start,
                                end=segment_end,
                                words=tuple(words),
                                id=len(converted),
                            )
                        )
                finally:
                    # The returned value is a generator in faster-whisper;
                    # release it after every bounded chunk before decoding the
                    # next one. This avoids retaining long-recording decoder
                    # state and prevents a native abort during model teardown.
                    del segments
                    gc.collect()
        except Exception as exc:
            raise AnalysisDependencyError(f"faster-whisper transcription failed: {type(exc).__name__}: {exc}") from exc
        finally:
            # Release the large ASR model before the alignment/SED stages
            # on 16 GB GPUs, including when conversion of a malformed model
            # result raises. This is cleanup only; it never changes the
            # selected device or silently falls back to CPU.
            if model is not None:
                runtime_model = getattr(model, "model", None)
                unload_model = getattr(runtime_model, "unload_model", None)
                if callable(unload_model):
                    try:
                        # CTranslate2 exposes an explicit unload boundary;
                        # using it avoids a native abort seen on Windows when
                        # a long-running Whisper object is destroyed directly.
                        unload_model()
                    except Exception:
                        # The subsequent object cleanup remains best-effort;
                        # transcription errors must not become hidden GPU
                        # fallbacks or mask the original failure.
                        pass
                del model
                gc.collect()
            try:
                import torch

                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return Transcript(
            segments=tuple(converted),
            language=str(getattr(info, "language", self.language)),
            backend=self.backend,
            model=self.model,
            compute_type=self.compute_type,
            device=self.device,
            model_version="faster-whisper-runtime",
            asr_segments=tuple(converted),
        )


def _iter_pcm_chunks(
    audio_path: str | Path,
    *,
    chunk_seconds: float,
) -> Iterator[tuple[float, Path]]:
    """Yield bounded temporary PCM WAVs while preserving source offsets.

    The project analysis audio is deliberately normalized to mono PCM16. A
    bounded file iterator keeps faster-whisper from decoding an entire
    30-minute sermon into one large NumPy array and never writes beside the
    user's source media.
    """

    try:
        chunk_seconds = float(chunk_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnalysisDependencyError("ASR chunk_seconds must be a finite value >= 30 seconds.") from exc
    if not math.isfinite(chunk_seconds) or chunk_seconds < 30.0:
        raise AnalysisDependencyError("ASR chunk_seconds must be a finite value >= 30 seconds.")
    path = Path(audio_path).resolve()
    if not path.is_file():
        raise AnalysisDependencyError(f"ASR audio does not exist: {path}")
    try:
        source = wave.open(str(path), "rb")
    except (OSError, wave.Error) as exc:
        raise AnalysisDependencyError(f"ASR audio is not a readable WAV: {path}") from exc
    with source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_count = source.getnframes()
        if channels < 1 or sample_width != 2 or sample_rate <= 0 or frame_count <= 0:
            raise AnalysisDependencyError(
                "ASR audio must be a non-empty PCM16 WAV with a positive sample rate."
            )
        frames_per_chunk = max(1, round(sample_rate * chunk_seconds))
        with tempfile.TemporaryDirectory(prefix="sermon-editor-asr-") as temporary_directory:
            frame_offset = 0
            chunk_index = 0
            while frame_offset < frame_count:
                frames_to_read = min(frames_per_chunk, frame_count - frame_offset)
                raw = source.readframes(frames_to_read)
                if not raw:
                    break
                chunk_path = Path(temporary_directory) / f"chunk-{chunk_index:05d}.wav"
                try:
                    with wave.open(str(chunk_path), "wb") as chunk:
                        chunk.setnchannels(channels)
                        chunk.setsampwidth(sample_width)
                        chunk.setframerate(sample_rate)
                        chunk.writeframes(raw)
                except (OSError, wave.Error) as exc:
                    raise AnalysisDependencyError(
                        f"Could not prepare bounded ASR audio chunk: {chunk_path}"
                    ) from exc
                yield frame_offset / sample_rate, chunk_path
                frame_offset += frames_to_read
                chunk_index += 1


def _pcm_chunk_count(audio_path: str | Path, *, chunk_seconds: float) -> int:
    """Return the number of bounded chunks without loading audio samples."""

    try:
        chunk_seconds = float(chunk_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnalysisDependencyError("ASR chunk_seconds must be a finite value >= 30 seconds.") from exc
    if not math.isfinite(chunk_seconds) or chunk_seconds < 30.0:
        raise AnalysisDependencyError("ASR chunk_seconds must be a finite value >= 30 seconds.")
    try:
        with wave.open(str(Path(audio_path).resolve()), "rb") as source:
            sample_rate = source.getframerate()
            frame_count = source.getnframes()
            if source.getnchannels() < 1 or source.getsampwidth() != 2 or sample_rate <= 0 or frame_count <= 0:
                raise AnalysisDependencyError(
                    "ASR audio must be a non-empty PCM16 WAV with a positive sample rate."
                )
    except (OSError, wave.Error) as exc:
        raise AnalysisDependencyError(f"ASR audio is not a readable WAV: {audio_path}") from exc
    frames_per_chunk = max(1, round(sample_rate * chunk_seconds))
    return (frame_count + frames_per_chunk - 1) // frames_per_chunk


def _transcribe_in_isolated_workers(
    asr: FasterWhisperASR,
    audio_path: Path,
    *,
    model_path: Path,
) -> Transcript:
    """Transcribe long input in child processes to contain native runtimes.

    CTranslate2 can abort the host interpreter while destroying a long-lived
    CUDA Whisper object on some Windows/Python combinations. A worker handles
    one bounded chunk and exits immediately after emitting its JSON result, so
    native teardown cannot terminate the GUI or the resumable project process.
    """

    converted: list[TranscriptSegment] = []
    language = asr.language
    for offset_seconds, chunk_path in _iter_pcm_chunks(
        audio_path,
        chunk_seconds=asr.chunk_seconds,
    ):
        command = [
            sys.executable,
            "-m",
            "sermon_editor.analysis.asr_worker",
            "--audio",
            str(chunk_path),
            "--model",
            str(model_path),
            "--language",
            asr.language,
            "--device",
            asr.device,
            "--compute-type",
            asr.compute_type,
            "--beam-size",
            str(asr.beam_size),
        ]
        try:
            result = subprocess.run(
                tuple(command),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3600.0,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise AnalysisDependencyError(
                f"Could not start isolated faster-whisper worker: {exc}"
            ) from exc
        payload = _parse_worker_result(result.stdout)
        if result.returncode != 0 or payload is None:
            detail = (result.stderr or result.stdout).strip()
            if len(detail) > 2000:
                detail = detail[-2000:]
            raise AnalysisDependencyError(
                "Isolated faster-whisper worker failed "
                f"(exit {result.returncode}) for {chunk_path.name}: {detail or 'no diagnostic output'}"
            )
        language = str(payload.get("language") or language)
        raw_segments = payload.get("segments", [])
        if not isinstance(raw_segments, list):
            raise AnalysisDependencyError("Isolated faster-whisper worker returned malformed segments.")
        for raw_segment in raw_segments:
            if not isinstance(raw_segment, dict):
                continue
            try:
                segment_start = float(raw_segment["start"]) + offset_seconds
                segment_end = float(raw_segment["end"]) + offset_seconds
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if (
                not math.isfinite(segment_start)
                or not math.isfinite(segment_end)
                or not 0 <= segment_start < segment_end
            ):
                continue
            words: list[TranscriptWord] = []
            raw_words = raw_segment.get("words", [])
            if isinstance(raw_words, list):
                for raw_word in raw_words:
                    for word in _valid_transcript_word(raw_word):
                        words.append(
                            TranscriptWord(
                                text=word.text,
                                start=word.start + offset_seconds,
                                end=word.end + offset_seconds,
                                probability=word.probability,
                                speaker=word.speaker,
                            )
                        )
            converted.append(
                TranscriptSegment(
                    text=str(raw_segment.get("text", "")),
                    start=segment_start,
                    end=segment_end,
                    words=tuple(words),
                    id=len(converted),
                )
            )
    return Transcript(
        segments=tuple(converted),
        language=language,
        backend=asr.backend,
        model=asr.model,
        compute_type=asr.compute_type,
        device=asr.device,
        model_version="faster-whisper-runtime-isolated-worker",
    )


def _parse_worker_result(stdout: str) -> dict[str, Any] | None:
    marker = "SERMON_ASR_RESULT="
    for line in reversed(str(stdout).splitlines()):
        if not line.startswith(marker):
            continue
        try:
            value = json.loads(line[len(marker) :])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def _resolve_local_whisper_model(
    model: str,
    *,
    download_root: str | None,
    download_model: object,
) -> Path:
    """Resolve a complete local CTranslate2 model without network fallback.

    ``faster-whisper`` accepts a model alias and normally resolves it through
    Hugging Face. Calling its resolver with ``local_files_only=True`` is safe,
    but passing an incomplete directory onward can still make the tokenizer
    package attempt ``from_pretrained``. Require every file used by the local
    runtime before constructing ``WhisperModel``.
    """

    model_path = Path(model).expanduser()
    if not model_path.is_dir():
        try:
            resolved = download_model(  # type: ignore[misc]
                model,
                local_files_only=True,
                cache_dir=download_root,
            )
        except Exception as exc:
            raise AnalysisDependencyError(
                f"Local faster-whisper model is not available: {model}. "
                "Populate the local cache explicitly; no model download is permitted."
            ) from exc
        model_path = Path(str(resolved)).expanduser()
    model_path = model_path.resolve()
    missing = _missing_whisper_model_files(model_path)
    if missing:
        raise AnalysisDependencyError(
            f"Local faster-whisper model is incomplete: {model_path}; missing {', '.join(missing)}. "
            "No model or tokenizer download is permitted."
        )
    return model_path


def _missing_whisper_model_files(model_path: Path) -> tuple[str, ...]:
    required = (
        model_path / "config.json",
        model_path / "model.bin",
        model_path / "preprocessor_config.json",
        model_path / "tokenizer.json",
    )
    missing = [str(path.name) for path in required if not path.is_file()]
    if not any(model_path.glob("vocabulary.*")):
        missing.append("vocabulary.*")
    return tuple(missing)


def _local_whisper_model_complete(model_path: str | Path) -> bool:
    """Return whether a local snapshot can be loaded without network access."""

    path = Path(model_path).expanduser()
    return path.is_dir() and not _missing_whisper_model_files(path)


def _valid_transcript_word(raw_word: object) -> tuple[TranscriptWord, ...]:
    if not isinstance(raw_word, dict):
        return ()
    try:
        start = float(raw_word["start"])
        end = float(raw_word["end"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return ()
    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
        return ()
    try:
        probability = (
            float(raw_word["probability"])
            if raw_word.get("probability") is not None
            else None
        )
    except (TypeError, ValueError, OverflowError):
        probability = None
    if probability is not None and not math.isfinite(probability):
        probability = None
    return (
        TranscriptWord(
            text=str(raw_word.get("text", "")),
            start=start,
            end=end,
            probability=probability,
            speaker=str(raw_word["speaker"]) if raw_word.get("speaker") else None,
        ),
    )
