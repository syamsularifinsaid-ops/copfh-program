"""Default WhisperX word alignment with a safe faster-whisper fallback."""

from __future__ import annotations

from dataclasses import dataclass, replace
import importlib
from importlib import metadata as importlib_metadata
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from .asr import Transcript, TranscriptWord


# This is the model selected by current WhisperX for Korean when no explicit
# model is supplied. It is recorded so a project can be audited even when the
# runtime's model loader is not available on a later machine.
DEFAULT_ALIGN_MODEL_NAMES = {
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
}


def whisperx_model_cache_root(
    cache_root: str | Path | None = None,
    language: str = "ko",
) -> Path:
    """Return the local Hugging Face cache root for the selected aligner.

    This helper is intentionally read-only.  It is shared by diagnostics so
    the UI can distinguish a missing package from a missing model without
    triggering a model download.
    """

    if cache_root is None:
        cache_root = os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache"))
            / "huggingface"
            / "hub",
        )
    model_name = DEFAULT_ALIGN_MODEL_NAMES.get(language, "whisperx-default-align-model")
    cache_slug = "models--" + model_name.replace("/", "--")
    return Path(cache_root).expanduser() / cache_slug


def whisperx_model_cache_present(
    cache_root: str | Path | None = None,
    language: str = "ko",
) -> bool:
    """Report whether a complete local snapshot is visible without downloading."""

    snapshots_root = whisperx_model_cache_root(cache_root, language) / "snapshots"
    if not snapshots_root.is_dir():
        return False
    for snapshot in snapshots_root.iterdir():
        if not snapshot.is_dir():
            continue
        config_present = (snapshot / "config.json").is_file()
        # Hugging Face may leave a tiny Git-LFS pointer in the snapshot when
        # the large object was not actually materialized. Do not call that a
        # usable local model; the Korean wav2vec2 aligner is well above 1 MiB.
        weights_present = any(
            (snapshot / filename).is_file()
            and (snapshot / filename).stat().st_size >= 1_048_576
            for filename in ("model.safetensors", "pytorch_model.bin")
        )
        if config_present and weights_present:
            return True
    return False


def whisperx_sentence_data_present() -> bool:
    """Check the local NLTK data required by WhisperX sentence splitting."""

    try:
        import nltk  # type: ignore[import-not-found]

        nltk.data.find("tokenizers/punkt_tab")
    except (ImportError, LookupError, OSError):
        return False
    return True


@dataclass(frozen=True)
class AlignmentResult:
    transcript: Transcript
    status: str
    backend: str | None
    model_version: str | None
    error: str | None = None
    confidence: float | None = None


def alignment_fingerprint(adapter: object) -> str:
    """Return the persisted identity of the selected alignment adapter."""

    method = getattr(adapter, "cache_fingerprint", None)
    if callable(method):
        return str(method())
    return f"{type(adapter).__module__}.{type(adapter).__qualname__}:v1"


class IdentityAlignmentAdapter:
    """Explicit alignment disablement that preserves ASR word timestamps."""

    def cache_fingerprint(self) -> str:
        return "identity:v1"

    def align(self, audio_path: str | Path, transcript: Transcript) -> AlignmentResult:
        del audio_path
        transcript = _ensure_asr_snapshot(transcript)
        return AlignmentResult(
            transcript=replace(
                transcript,
                alignment_status="ASR_FALLBACK",
                alignment_backend="none",
                alignment_fingerprint=self.cache_fingerprint(),
                alignment_model_version=None,
                alignment_confidence=None,
            ),
            status="ASR_FALLBACK",
            backend=None,
            model_version=None,
            confidence=None,
        )


@dataclass
class WhisperXAlignmentAdapter:
    """Run local-only WhisperX forced alignment after faster-whisper ASR."""

    language: str = "ko"
    device: str = "cuda"
    model_dir: str | Path | None = None
    python_path: str | Path | None = None

    def __post_init__(self) -> None:
        if self.python_path is None:
            configured = os.environ.get("SERMON_EDITOR_WHISPERX_PYTHON")
            if configured and configured.strip():
                self.python_path = configured.strip()

    def runtime_model_version(self) -> str:
        version = _whisperx_model_version(self.language)
        runtime = _resolve_whisperx_python(self.python_path)
        if runtime is not None:
            version += f";runtime-python={runtime}"
        return version

    def cache_fingerprint(self) -> str:
        suffix = ""
        if self.model_dir:
            suffix = f":model-dir={Path(self.model_dir).expanduser().resolve()}"
        runtime = _resolve_whisperx_python(self.python_path)
        if runtime is not None:
            suffix += f":python={runtime}"
        return (
            f"whisperx:v3:{self.language}:{self.device}:"
            f"{self.runtime_model_version()}{suffix}"
        )

    def align(self, audio_path: str | Path, transcript: Transcript) -> AlignmentResult:
        transcript = _ensure_asr_snapshot(transcript)
        fingerprint = self.cache_fingerprint()
        attempted_model_version = self.runtime_model_version()
        if self.python_path is not None:
            return _align_with_external_worker(
                audio_path,
                transcript,
                fingerprint=fingerprint,
                attempted_model_version=attempted_model_version,
                python_path=self.python_path,
                language=self.language,
                device=self.device,
                model_dir=self.model_dir,
            )
        try:
            import whisperx  # type: ignore[import-not-found]
        except ImportError as exc:
            return _whisperx_unavailable(
                transcript,
                fingerprint,
                attempted_model_version,
                str(exc),
            )
        # WhisperX 3.8.x exposes a generic top-level wrapper whose signature
        # is ``(*args, **kwargs)`` even though the real implementation in
        # ``whisperx.alignment`` exposes the local-only ``model_cache_only``
        # parameter. Inspect the implementation module first so a supported
        # runtime is not incorrectly demoted to the ASR fallback.
        alignment_module = getattr(whisperx, "alignment", None)
        if alignment_module is None:
            try:
                alignment_module = importlib.import_module("whisperx.alignment")
            except (ImportError, ModuleNotFoundError):
                alignment_module = None
        load_align_model = getattr(alignment_module, "load_align_model", None)
        if not callable(load_align_model):
            load_align_model = getattr(whisperx, "load_align_model", None)
        if not callable(load_align_model):
            return _whisperx_unavailable(
                transcript,
                fingerprint,
                attempted_model_version,
                "WhisperX does not expose load_align_model.",
            )
        try:
            parameters = inspect.signature(load_align_model).parameters
        except (TypeError, ValueError) as exc:
            return _whisperx_unavailable(
                transcript,
                fingerprint,
                attempted_model_version,
                f"WhisperX API signature could not be inspected: {exc}",
            )
        # WhisperX otherwise calls Hugging Face/torchaudio download paths for a
        # missing aligner. Only use versions exposing an explicit local-cache
        # switch; an older API is unavailable rather than allowed to download.
        if "model_cache_only" not in parameters:
            return _whisperx_unavailable(
                transcript,
                fingerprint,
                attempted_model_version,
                "This WhisperX version has no local-only alignment model option; automatic downloads are disabled.",
            )
        try:
            import nltk  # type: ignore[import-not-found]

            nltk.data.find("tokenizers/punkt_tab")
        except (ImportError, LookupError) as exc:
            return _whisperx_unavailable(
                transcript,
                fingerprint,
                attempted_model_version,
                "WhisperX sentence-splitting data is not installed locally; automatic NLTK downloads are disabled: "
                + str(exc),
            )
        kwargs: dict[str, object] = {
            "language_code": self.language,
            "device": self.device,
            "model_cache_only": True,
        }
        if self.model_dir is not None:
            model_dir = Path(self.model_dir).expanduser().resolve()
            if not model_dir.is_dir():
                return _whisperx_unavailable(
                    transcript,
                    fingerprint,
                    attempted_model_version,
                    f"WhisperX model_dir does not exist: {model_dir}",
                )
            if "model_dir" not in parameters:
                return _whisperx_unavailable(
                    transcript,
                    fingerprint,
                    attempted_model_version,
                    "This WhisperX version cannot use the configured local model_dir.",
                )
            kwargs["model_dir"] = str(model_dir)
        model_a = None
        try:
            model_a, metadata = load_align_model(**kwargs)
            result = whisperx.align(
                transcript.to_dict()["segments"],
                model_a,
                metadata,
                str(Path(audio_path).resolve()),
                self.device,
                return_char_alignments=False,
            )
            aligned, aligned_count, total_count, confidence = _replace_word_times_with_metrics(
                transcript, result
            )
            if total_count > 0 and aligned_count == 0:
                return _whisperx_failure(
                    transcript,
                    fingerprint,
                    attempted_model_version,
                    "WhisperX returned no valid word timestamps; faster-whisper timestamps were retained.",
                )
            status = "PASS" if aligned_count == total_count else "PARTIAL"
            transcript_status = "ALIGNED" if status == "PASS" else "PARTIAL"
            return AlignmentResult(
                transcript=replace(
                    aligned,
                    alignment_status=transcript_status,
                    alignment_backend="whisperx",
                    alignment_fingerprint=fingerprint,
                    alignment_model_version=attempted_model_version,
                    alignment_confidence=confidence,
                ),
                status=status,
                backend="whisperx",
                model_version=attempted_model_version,
                confidence=confidence,
            )
        except Exception as exc:
            return _whisperx_failure(
                transcript,
                fingerprint,
                attempted_model_version,
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            # Keep the 16 GB GPU lifecycle sequential. WhisperX must not keep
            # its alignment model resident when SED starts.
            del model_a
            try:
                import torch

                if self.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _whisperx_unavailable(
    transcript: Transcript,
    fingerprint: str,
    model_version: str,
    error: str,
) -> AlignmentResult:
    return AlignmentResult(
        transcript=replace(
            transcript,
            alignment_status="ASR_FALLBACK",
            alignment_backend="whisperx-unavailable",
            alignment_fingerprint=fingerprint,
            alignment_model_version=model_version,
            alignment_confidence=0.0,
        ),
        status="UNAVAILABLE",
        backend="whisperx",
        model_version=model_version,
        confidence=0.0,
        error=error,
    )


def _whisperx_failure(
    transcript: Transcript,
    fingerprint: str,
    model_version: str,
    error: str,
) -> AlignmentResult:
    return AlignmentResult(
        transcript=replace(
            transcript,
            alignment_status="ASR_FALLBACK",
            alignment_backend="whisperx-failed",
            alignment_fingerprint=fingerprint,
            alignment_model_version=model_version,
            alignment_confidence=0.0,
        ),
        status="FAILED_FALLBACK",
        backend="whisperx",
        model_version=model_version,
        confidence=0.0,
        error=error,
    )


def _ensure_asr_snapshot(transcript: Transcript) -> Transcript:
    if transcript.asr_segments is not None:
        return transcript
    return replace(transcript, asr_segments=transcript.segments)


def _replace_word_times_with_metrics(
    transcript: Transcript,
    result: object,
) -> tuple[Transcript, int, int, float]:
    """Copy valid WhisperX word times and return coverage-based confidence."""

    total_count = sum(len(segment.words) for segment in transcript.segments)
    if not isinstance(result, dict):
        return transcript, 0, total_count, 0.0
    aligned_segments = result.get("segments")
    if not isinstance(aligned_segments, (list, tuple)):
        return transcript, 0, total_count, 0.0
    segments = []
    aligned_count = 0
    scores: list[float] = []
    for index, segment in enumerate(transcript.segments):
        aligned = aligned_segments[index] if index < len(aligned_segments) else {}
        aligned_words = aligned.get("words", []) if isinstance(aligned, dict) else []
        if not isinstance(aligned_words, (list, tuple)):
            aligned_words = []
        words: list[TranscriptWord] = []
        for word_index, word in enumerate(segment.words):
            candidate = aligned_words[word_index] if word_index < len(aligned_words) else {}
            if isinstance(candidate, dict) and candidate.get("start") is not None and candidate.get("end") is not None:
                try:
                    start = float(candidate["start"])
                    end = float(candidate["end"])
                    if math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
                        words.append(replace(word, start=start, end=end))
                        aligned_count += 1
                        raw_score = candidate.get("score", candidate.get("probability"))
                        if raw_score is not None:
                            score = float(raw_score)
                            if math.isfinite(score) and 0.0 <= score <= 1.0:
                                scores.append(score)
                        continue
                except (TypeError, ValueError, OverflowError):
                    pass
            words.append(word)
        segments.append(replace(segment, words=tuple(words)))
    coverage = aligned_count / total_count if total_count else 1.0
    score_mean = sum(scores) / len(scores) if scores else coverage
    # WhisperX's word score is the confidence when it is available. For
    # runtimes that omit scores, coverage is the conservative substitute.
    confidence = max(0.0, min(1.0, score_mean))
    return replace(transcript, segments=tuple(segments)), aligned_count, total_count, confidence


def _replace_word_times(transcript: Transcript, result: object) -> Transcript:
    """Copy only valid WhisperX word times, preserving unmatched ASR words."""

    return _replace_word_times_with_metrics(transcript, result)[0]


def _whisperx_model_version(language: str) -> str:
    try:
        package_version = importlib_metadata.version("whisperx")
    except importlib_metadata.PackageNotFoundError:
        package_version = "not-installed"
    except Exception:
        package_version = "unknown"
    model_name = DEFAULT_ALIGN_MODEL_NAMES.get(language, "whisperx-default-align-model")
    return f"whisperx={package_version};align-model={model_name}"


def _resolve_whisperx_python(value: str | Path | None) -> Path | None:
    if value is None or not str(value).strip():
        return None
    path = Path(value).expanduser()
    # Accepting whisperx.exe as a convenience avoids a confusing failure when
    # a user selects the console entry point from the venv's Scripts folder.
    if path.name.lower() == "whisperx.exe":
        path = path.with_name("python.exe")
    return path.resolve()


def _align_with_external_worker(
    audio_path: str | Path,
    transcript: Transcript,
    *,
    fingerprint: str,
    attempted_model_version: str,
    python_path: str | Path,
    language: str,
    device: str,
    model_dir: str | Path | None,
) -> AlignmentResult:
    runtime = _resolve_whisperx_python(python_path)
    if runtime is None or not runtime.is_file():
        return _whisperx_unavailable(
            transcript,
            fingerprint,
            attempted_model_version,
            f"Configured WhisperX Python runtime does not exist: {runtime or python_path}",
        )
    worker = Path(__file__).with_name("whisperx_worker.py").resolve()
    if not worker.is_file():
        return _whisperx_failure(
            transcript,
            fingerprint,
            attempted_model_version,
            f"WhisperX worker is missing: {worker}",
        )
    command = [
        str(runtime),
        str(worker),
        "--audio",
        str(Path(audio_path).resolve()),
        "--language",
        language,
        "--device",
        device,
    ]
    if model_dir is not None:
        command.extend(["--model-dir", str(Path(model_dir).expanduser().resolve())])
    try:
        result = subprocess.run(
            tuple(command),
            input=json.dumps(transcript.to_dict(), ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3600.0,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return _whisperx_failure(
            transcript,
            fingerprint,
            attempted_model_version,
            f"WhisperX isolated worker could not start: {type(exc).__name__}: {exc}",
        )
    payload = _parse_worker_result(result.stdout)
    if result.returncode != 0 or payload is None:
        detail = (result.stderr or result.stdout).strip()
        if len(detail) > 4000:
            detail = detail[-4000:]
        return _whisperx_failure(
            transcript,
            fingerprint,
            attempted_model_version,
            "WhisperX isolated worker failed "
            f"(exit {result.returncode}): {detail or 'no diagnostic output'}",
        )
    aligned, aligned_count, total_count, confidence = _replace_word_times_with_metrics(
        transcript,
        {"segments": payload.get("segments", [])},
    )
    if total_count > 0 and aligned_count == 0:
        return _whisperx_failure(
            transcript,
            fingerprint,
            attempted_model_version,
            "WhisperX returned no valid word timestamps; faster-whisper timestamps were retained.",
        )
    status = "PASS" if aligned_count == total_count else "PARTIAL"
    model_version = str(payload.get("model_version") or attempted_model_version)
    return AlignmentResult(
        transcript=replace(
            aligned,
            alignment_status="ALIGNED" if status == "PASS" else "PARTIAL",
            alignment_backend="whisperx-subprocess",
            alignment_fingerprint=fingerprint,
            alignment_model_version=model_version,
            alignment_confidence=confidence,
        ),
        status=status,
        backend="whisperx",
        model_version=model_version,
        confidence=confidence,
    )


def _parse_worker_result(stdout: str) -> dict[str, Any] | None:
    marker = "SERMON_WHISPERX_RESULT="
    for line in reversed(str(stdout).splitlines()):
        if not line.startswith(marker):
            continue
        try:
            value = json.loads(line[len(marker) :])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None
    return None


def inspect_whisperx_runtime(value: str | Path) -> dict[str, object]:
    """Inspect a configured isolated WhisperX Python without loading a model."""

    runtime = _resolve_whisperx_python(value)
    report: dict[str, object] = {
        "configured_path": str(runtime or value),
        "exists": bool(runtime and runtime.is_file()),
        "installed": False,
        "version": "not-installed",
        "sentence_data_present": False,
        "error": None,
    }
    if runtime is None or not runtime.is_file():
        report["error"] = f"Configured WhisperX Python runtime does not exist: {runtime or value}"
        return report
    probe = (
        "import importlib.metadata as m, json\n"
        "import whisperx\n"
        "version=m.version('whisperx')\n"
        "import nltk\n"
        "try:\n"
        "    nltk.data.find('tokenizers/punkt_tab')\n"
        "    sentence=True\n"
        "except (LookupError, OSError):\n"
        "    sentence=False\n"
        "print('SERMON_WHISPERX_STATUS=' + json.dumps({'version': version, 'sentence_data_present': sentence}))\n"
    )
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        }
    )
    try:
        result = subprocess.run(
            (str(runtime), "-c", probe),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60.0,
            check=False,
            shell=False,
            env=environment,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    marker = "SERMON_WHISPERX_STATUS="
    payload = None
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(marker):
            try:
                candidate = json.loads(line[len(marker) :])
            except json.JSONDecodeError:
                candidate = None
            if isinstance(candidate, dict):
                payload = candidate
            break
    if result.returncode != 0 or payload is None:
        detail = (result.stderr or result.stdout).strip()
        report["error"] = detail[-2000:] if detail else f"exit code {result.returncode}"
        return report
    report["installed"] = True
    report["version"] = str(payload.get("version") or "unknown")
    report["sentence_data_present"] = bool(payload.get("sentence_data_present"))
    return report
