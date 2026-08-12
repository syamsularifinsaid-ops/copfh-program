"""One-shot isolated faster-whisper worker for long Windows recordings."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _configure_console_encoding() -> None:
    """Keep worker diagnostics/JSON UTF-8 even on a Korean Windows console."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="backslashreplace")
            except (OSError, ValueError):
                # Subprocess pipes and test capture streams may not allow
                # reconfiguration; the parent still decodes with replacement.
                pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sermon-editor-asr-worker")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--language", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--compute-type", required=True)
    parser.add_argument("--beam-size", type=int, required=True)
    return parser


def _run(args: argparse.Namespace) -> int:
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model = WhisperModel(
            str(args.model.resolve()),
            device=args.device,
            compute_type=args.compute_type,
            local_files_only=True,
        )
        segments, info = model.transcribe(
            str(args.audio.resolve()),
            language=args.language,
            beam_size=args.beam_size,
            word_timestamps=True,
            vad_filter=False,
        )
        raw_segments: list[dict[str, object]] = []
        for segment in segments:
            words: list[dict[str, object]] = []
            for word in getattr(segment, "words", ()) or ():
                if word.start is None or word.end is None:
                    continue
                words.append(
                    {
                        "text": str(word.word),
                        "start": word.start,
                        "end": word.end,
                        "probability": word.probability,
                    }
                )
            raw_segments.append(
                {
                    "text": str(segment.text),
                    "start": segment.start,
                    "end": segment.end,
                    "words": words,
                }
            )
        payload = {
            "language": str(getattr(info, "language", args.language)),
            "segments": raw_segments,
        }
        print("SERMON_ASR_RESULT=" + json.dumps(payload, ensure_ascii=False), flush=True)
        # Exit while this stack frame is still alive. Returning first would
        # destroy the local CTranslate2/Whisper objects before the module-level
        # os._exit below runs, and that native destructor can abort Windows
        # processes after a long decode has already produced valid JSON.
        sys.stdout.flush()
        os._exit(0)
    except Exception as exc:
        print(
            f"SERMON_ASR_ERROR={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 2


if __name__ == "__main__":
    _configure_console_encoding()
    exit_code = _run(_parser().parse_args())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
