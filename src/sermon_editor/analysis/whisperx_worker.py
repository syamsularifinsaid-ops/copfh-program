"""One-shot isolated WhisperX forced-alignment worker for Windows.

The parent application may use a different CUDA/PyTorch environment for
faster-whisper, Silero VAD, and PANNs.  This worker keeps WhisperX imports and
native teardown in the configured alignment environment, then exits after the
JSON result is emitted.  It never downloads models or sentence data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path


DEFAULT_ALIGN_MODEL_NAMES = {
    "ko": "kresnik/wav2vec2-large-xlsr-korean",
}


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="backslashreplace")
            except (OSError, ValueError):
                pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sermon-editor-whisperx-worker")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--model-dir", type=Path)
    return parser


def _model_version(language: str) -> str:
    try:
        package_version = importlib_metadata.version("whisperx")
    except importlib_metadata.PackageNotFoundError:
        package_version = "not-installed"
    except Exception:
        package_version = "unknown"
    model_name = DEFAULT_ALIGN_MODEL_NAMES.get(language, "whisperx-default-align-model")
    return f"whisperx={package_version};align-model={model_name}"


def _load_align_model_loader(whisperx):
    # WhisperX 3.8.x exposes a generic top-level wrapper with an opaque
    # signature.  The implementation module exposes model_cache_only and is
    # the authoritative local-only API.
    alignment_module = getattr(whisperx, "alignment", None)
    if alignment_module is None:
        try:
            import importlib

            alignment_module = importlib.import_module("whisperx.alignment")
        except (ImportError, ModuleNotFoundError):
            alignment_module = None
    loader = getattr(alignment_module, "load_align_model", None)
    if not callable(loader):
        loader = getattr(whisperx, "load_align_model", None)
    if not callable(loader):
        raise RuntimeError("WhisperX does not expose load_align_model.")
    return loader


def _run(args: argparse.Namespace) -> int:
    # These flags are defense in depth.  The adapter also requires the
    # model_cache_only API and never passes a download-enabled call.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        import whisperx  # type: ignore[import-not-found]
        import nltk  # type: ignore[import-not-found]

        if not args.audio.is_file():
            raise FileNotFoundError(f"WhisperX audio does not exist: {args.audio}")
        nltk.data.find("tokenizers/punkt_tab")
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("WhisperX worker transcript payload must be an object.")
        segments = payload.get("segments", [])
        if not isinstance(segments, list):
            raise ValueError("WhisperX worker transcript segments must be a list.")

        loader = _load_align_model_loader(whisperx)
        import inspect

        parameters = inspect.signature(loader).parameters
        if "model_cache_only" not in parameters:
            raise RuntimeError(
                "This WhisperX version has no local-only alignment model option; automatic downloads are disabled."
            )
        kwargs: dict[str, object] = {
            "language_code": args.language,
            "device": args.device,
            "model_cache_only": True,
        }
        if args.model_dir is not None:
            model_dir = args.model_dir.expanduser().resolve()
            if not model_dir.is_dir():
                raise FileNotFoundError(f"WhisperX model_dir does not exist: {model_dir}")
            if "model_dir" not in parameters:
                raise RuntimeError("This WhisperX version cannot use the configured local model_dir.")
            kwargs["model_dir"] = str(model_dir)

        model_a, metadata = loader(**kwargs)
        result = whisperx.align(
            segments,
            model_a,
            metadata,
            str(args.audio.resolve()),
            args.device,
            return_char_alignments=False,
        )
        aligned_segments = result.get("segments", []) if isinstance(result, dict) else []
        if not isinstance(aligned_segments, list):
            aligned_segments = []
        output = {
            "model_version": _model_version(args.language),
            "segments": aligned_segments,
        }
        print("SERMON_WHISPERX_RESULT=" + json.dumps(output, ensure_ascii=False), flush=True)
        # Do not let native torch/torchaudio destructors tear down the parent
        # process.  The parent owns the next stage and will use its own cache.
        sys.stdout.flush()
        os._exit(0)
    except Exception as exc:
        print(f"SERMON_WHISPERX_ERROR={type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    _configure_console_encoding()
    exit_code = _run(_parser().parse_args())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
