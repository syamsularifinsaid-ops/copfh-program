from __future__ import annotations

import sys
import wave
import json
from types import SimpleNamespace

from sermon_editor.analysis.alignment import IdentityAlignmentAdapter, WhisperXAlignmentAdapter
from sermon_editor.analysis.asr import (
    FasterWhisperASR,
    Transcript,
    TranscriptSegment,
    TranscriptWord,
    _resolve_local_whisper_model,
    _local_whisper_model_complete,
)
from sermon_editor.analysis.sed import SEDFrameScore, aggregate_sed_events
from sermon_editor.analysis.sed import PannsSEDAdapter, _panns_target_indexes, inspect_panns_labels
import sermon_editor.analysis.sed as sed_module
from sermon_editor.analysis.vad import AnalysisDependencyError
from sermon_editor.analysis.vad import StaticVADAdapter


def test_static_vad_unions_intervals() -> None:
    result = StaticVADAdapter(((0.2, 0.5), (0.49, 0.8))).run("unused.wav")
    assert result.intervals == ((0.2, 0.8),)


def test_sed_aggregation_maps_target_labels_and_merges_frames() -> None:
    frames = [
        SEDFrameScore("Cough", 1.00, 1.05, 0.80, "panns", "v1"),
        SEDFrameScore("cough", 1.05, 1.10, 0.90, "panns", "v1"),
        SEDFrameScore("Throat clearing", 2.00, 2.05, 0.95, "panns", "v1"),
        SEDFrameScore("speech", 3.00, 3.10, 0.99, "panns", "v1"),
    ]
    events = aggregate_sed_events(frames, candidate_threshold=0.65, merge_gap_seconds=0.20)
    assert [(event.type, event.raw_start, event.raw_end) for event in events] == [
        ("cough", 1.0, 1.1),
        ("throat_clear", 2.0, 2.05),
    ]


def test_sed_aggregation_does_not_merge_across_protected_speech() -> None:
    frames = [
        SEDFrameScore("Cough", 1.00, 1.05, 0.90, "panns", "v1"),
        SEDFrameScore("Cough", 1.15, 1.20, 0.90, "panns", "v1"),
    ]
    events = aggregate_sed_events(
        frames,
        merge_gap_seconds=0.20,
        protected_intervals=((1.05, 1.15),),
    )
    assert [(event.raw_start, event.raw_end) for event in events] == [(1.0, 1.05), (1.15, 1.2)]


def test_identity_alignment_preserves_asr_words() -> None:
    transcript = Transcript(
        segments=(
            TranscriptSegment(
                text=" 안녕",
                start=0.0,
                end=0.8,
                words=(TranscriptWord(" 안녕", 0.1, 0.7, 0.9),),
            ),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    result = IdentityAlignmentAdapter().align("audio.wav", transcript)
    assert result.status == "ASR_FALLBACK"
    assert result.transcript.words[0].start == 0.1
    assert result.transcript.alignment_fingerprint == "identity:v1"


def test_whisperx_alignment_has_explicit_cache_identity() -> None:
    adapter = WhisperXAlignmentAdapter(language="ko", device="cuda")
    fingerprint = adapter.cache_fingerprint()
    assert fingerprint.startswith("whisperx:v3:ko:cuda:")
    assert "align-model=" in fingerprint


def test_whisperx_adapter_accepts_isolated_runtime_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("SERMON_EDITOR_WHISPERX_PYTHON", "C:/venvs/whisperx/Scripts/python.exe")
    adapter = WhisperXAlignmentAdapter()
    assert str(adapter.python_path).endswith("whisperx/Scripts/python.exe")


def test_whisperx_external_runtime_uses_isolated_worker_and_preserves_asr(
    monkeypatch, tmp_path
) -> None:
    runtime = tmp_path / "python.exe"
    runtime.write_bytes(b"fixture-python")
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = tuple(command)
        captured["input"] = kwargs["input"]
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "SERMON_WHISPERX_RESULT="
                + json.dumps(
                    {
                        "model_version": "whisperx=3.8.6;align-model=korean",
                        "segments": [
                            {"words": [{"start": 0.34, "end": 0.71, "score": 0.91}]}
                        ],
                    }
                )
            ),
            stderr="",
        )

    monkeypatch.setattr("sermon_editor.analysis.alignment.subprocess.run", fake_run)
    transcript = Transcript(
        segments=(
            TranscriptSegment("말씀", 0.0, 1.0, (TranscriptWord("말씀", 0.2, 0.8),)),
        ),
        language="ko",
        backend="faster-whisper",
        model="large-v3",
        compute_type="float16",
        device="cuda",
    )
    result = WhisperXAlignmentAdapter(python_path=runtime).align("audio.wav", transcript)

    assert result.status == "PASS"
    assert result.backend == "whisperx"
    assert result.transcript.alignment_backend == "whisperx-subprocess"
    assert result.transcript.words[0].start == 0.34
    assert result.transcript.asr_words[0].start == 0.2
    assert result.model_version == "whisperx=3.8.6;align-model=korean"
    assert "whisperx_worker.py" in str(captured["command"])
    assert json.loads(str(captured["input"]))["segments"][0]["words"][0]["start"] == 0.2


def test_whisperx_refuses_api_without_local_only_model_gate(monkeypatch) -> None:
    called = False

    def load_align_model(language_code, device):
        nonlocal called
        called = True
        raise AssertionError("unsafe WhisperX API must not be called")

    fake_whisperx = SimpleNamespace(load_align_model=load_align_model)
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    transcript = Transcript(
        segments=(),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    result = WhisperXAlignmentAdapter().align("unused.wav", transcript)
    assert result.status == "UNAVAILABLE"
    assert result.transcript.alignment_status == "ASR_FALLBACK"
    assert "automatic downloads are disabled" in str(result.error)
    assert called is False


def test_whisperx_alignment_is_primary_and_preserves_original_asr_snapshot(monkeypatch) -> None:
    def load_align_model(language_code, device, model_cache_only, model_dir=None):
        assert language_code == "ko"
        assert device == "cuda"
        assert model_cache_only is True
        return object(), {"language": "ko"}

    def align(segments, model, metadata, audio_path, device, return_char_alignments=False):
        assert len(segments) == 1
        assert return_char_alignments is False
        return {
            "segments": [
                {
                    "words": [
                        {"word": "말씀", "start": 0.24, "end": 0.76, "score": 0.92},
                    ]
                }
            ]
        }

    def top_level_wrapper(*args, **kwargs):
        raise AssertionError("the generic top-level WhisperX wrapper must not be inspected or called")

    fake_whisperx = SimpleNamespace(
        load_align_model=top_level_wrapper,
        alignment=SimpleNamespace(load_align_model=load_align_model),
        align=align,
    )
    fake_nltk = SimpleNamespace(data=SimpleNamespace(find=lambda resource: True))
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(sys.modules, "nltk", fake_nltk)
    transcript = Transcript(
        segments=(
            TranscriptSegment(
                "말씀",
                0.0,
                1.0,
                (TranscriptWord("말씀", 0.2, 0.8, 0.9),),
            ),
        ),
        language="ko",
        backend="faster-whisper",
        model="large-v3",
        compute_type="float16",
        device="cuda",
    )
    result = WhisperXAlignmentAdapter().align("audio.wav", transcript)
    assert result.status == "PASS"
    assert result.transcript.words[0].start == 0.24
    assert result.transcript.asr_words[0].start == 0.2
    assert result.transcript.alignment_status == "ALIGNED"
    assert result.transcript.alignment_confidence == 0.92
    assert "align-model=" in str(result.transcript.alignment_model_version)


def test_whisperx_invalid_alignment_returns_nonfatal_fallback(monkeypatch) -> None:
    def load_align_model(language_code, device, model_cache_only, model_dir=None):
        return object(), {"language": language_code}

    fake_whisperx = SimpleNamespace(
        load_align_model=load_align_model,
        align=lambda *args, **kwargs: {"segments": [{"words": [{"start": None, "end": None}]}]},
    )
    fake_nltk = SimpleNamespace(data=SimpleNamespace(find=lambda resource: True))
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(sys.modules, "nltk", fake_nltk)
    transcript = Transcript(
        segments=(
            TranscriptSegment("말씀", 0.0, 1.0, (TranscriptWord("말씀", 0.2, 0.8),)),
        ),
        language="ko",
        backend="faster-whisper",
        model="large-v3",
        compute_type="float16",
        device="cuda",
    )
    result = WhisperXAlignmentAdapter().align("audio.wav", transcript)
    assert result.status == "FAILED_FALLBACK"
    assert result.transcript.words[0].start == 0.2
    assert result.transcript.alignment_status == "ASR_FALLBACK"
    assert result.transcript.alignment_confidence == 0.0
    assert result.model_version is not None


def test_alignment_preserves_asr_time_when_whisperx_returns_invalid_time() -> None:
    from sermon_editor.analysis.alignment import _replace_word_times

    transcript = Transcript(
        segments=(
            TranscriptSegment(
                "말씀",
                0.0,
                1.0,
                (TranscriptWord("말씀", 0.2, 0.8),),
            ),
        ),
        language="ko",
        backend="fixture",
        model="fixture",
        compute_type="float16",
        device="cuda",
    )
    aligned = _replace_word_times(
        transcript,
        {"segments": [{"words": [{"start": float("nan"), "end": 0.9}]}]},
    )
    assert aligned.words[0].start == 0.2
    assert aligned.words[0].end == 0.8


def test_panns_does_not_auto_download_missing_checkpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sed_module, "_default_panns_checkpoint", lambda: tmp_path / "missing.pth")
    try:
        PannsSEDAdapter().detect("missing.wav")
    except AnalysisDependencyError as exc:
        assert "auto-download" in str(exc)
    else:
        raise AssertionError("missing PANNs checkpoint should be an explicit dependency error")


def test_panns_target_label_selection_is_explicit() -> None:
    labels = [{"display_name": "Cough", "index": 10}, {"display_name": "Speech", "index": 11}]
    assert _panns_target_indexes(labels, requested_labels=("Cough",)) == {"cough": 10}


def test_panns_cache_fingerprint_changes_when_local_asset_changes(tmp_path) -> None:
    checkpoint = tmp_path / "checkpoint.pth"
    labels = tmp_path / "labels.csv"
    checkpoint.write_bytes(b"checkpoint-v1")
    labels.write_text("labels-v1", encoding="utf-8")
    adapter = PannsSEDAdapter(checkpoint_path=checkpoint, labels_path=labels)
    first = adapter.cache_fingerprint()
    checkpoint.write_bytes(b"checkpoint-v2")
    assert adapter.cache_fingerprint() != first


def test_panns_runtime_version_is_part_of_cache_identity(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(sed_module.importlib_metadata, "version", lambda name: "9.9.9")
    adapter = PannsSEDAdapter(checkpoint_path=tmp_path / "checkpoint.pth", labels_path=tmp_path / "labels.csv")
    assert adapter.runtime_model_version() == "panns-inference-9.9.9"
    assert "panns-inference-9.9.9" in adapter.cache_fingerprint()


def test_panns_label_inspection_accepts_required_audioset_classes(tmp_path) -> None:
    labels = tmp_path / "class_labels_indices.csv"
    labels.write_text(
        "index,mid,display_name\n"
        "0,/m/01,Cough\n"
        "1,/m/02,Throat clearing\n"
        "2,/m/03,Speech\n",
        encoding="utf-8",
    )
    report = inspect_panns_labels(labels)
    assert report["valid"] is True
    assert report["found"] == {"cough": 0, "throat_clear": 1}
    assert report["missing"] == []


def test_panns_label_inspection_rejects_missing_required_class(tmp_path) -> None:
    labels = tmp_path / "class_labels_indices.csv"
    labels.write_text("index,mid,display_name\n0,/m/01,Cough\n", encoding="utf-8")
    report = inspect_panns_labels(labels)
    assert report["valid"] is False
    assert report["missing"] == ["throat_clear"]
    assert "missing required AudioSet classes" in str(report["error"])


def test_asr_refuses_implicit_model_downloads() -> None:
    try:
        FasterWhisperASR(local_files_only=False).transcribe("unused.wav")
    except AnalysisDependencyError as exc:
        assert "Automatic ASR model downloads are disabled" in str(exc)
    else:
        raise AssertionError("ASR must not download model binaries implicitly")


def test_asr_rejects_incomplete_local_model_before_runtime_load(tmp_path) -> None:
    model_dir = tmp_path / "large-v3"
    model_dir.mkdir()

    def unexpected_download(*args, **kwargs):
        raise AssertionError("local model resolver must not download")

    try:
        _resolve_local_whisper_model(
            str(model_dir),
            download_root=None,
            download_model=unexpected_download,
        )
    except AnalysisDependencyError as exc:
        assert "model is incomplete" in str(exc)
    else:
        raise AssertionError("incomplete local model must be rejected")


def test_asr_long_recording_is_processed_in_bounded_chunks(tmp_path, monkeypatch) -> None:
    audio = tmp_path / "long-analysis.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(1000)
        handle.writeframes(b"\x00\x00" * 61_000)

    calls: list[tuple[str, float]] = []

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, chunk, **kwargs):
            with wave.open(str(chunk), "rb") as handle:
                duration = handle.getnframes() / handle.getframerate()
            calls.append((str(chunk), duration))
            segment = SimpleNamespace(
                start=0.1,
                end=min(0.5, duration),
                text=" 테스트",
                words=(
                    SimpleNamespace(
                        start=0.2,
                        end=min(0.4, duration),
                        probability=0.9,
                        word=" 테스트",
                    ),
                ),
            )
            return iter((segment,)), SimpleNamespace(language="ko")

    fake_module = SimpleNamespace(WhisperModel=FakeWhisperModel)
    fake_utils = SimpleNamespace(download_model=lambda *args, **kwargs: "unused")
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_utils)
    monkeypatch.setattr(FasterWhisperASR, "_check_gpu", lambda self: None)
    monkeypatch.setattr(
        "sermon_editor.analysis.asr._resolve_local_whisper_model",
        lambda *args, **kwargs: tmp_path,
    )

    transcript = FasterWhisperASR(
        chunk_seconds=30.0,
        isolate_long_recordings=False,
    ).transcribe(audio)

    assert [round(duration, 3) for _path, duration in calls] == [30.0, 30.0, 1.0]
    assert [round(segment.start, 3) for segment in transcript.segments] == [0.1, 30.1, 60.1]
    assert [round(word.start, 3) for word in transcript.words] == [0.2, 30.2, 60.2]


def test_model_status_helper_requires_all_local_runtime_files(tmp_path) -> None:
    model_dir = tmp_path / "snapshot"
    model_dir.mkdir()
    assert _local_whisper_model_complete(model_dir) is False
    for name in ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"):
        (model_dir / name).write_bytes(b"fixture")
    assert _local_whisper_model_complete(model_dir) is True


def test_transcript_cache_skips_malformed_segment_ids_and_times() -> None:
    from sermon_editor.analysis.asr import Transcript

    transcript = Transcript.from_dict(
        {
            "segments": [
                {"start": 0.0, "end": 1.0, "id": "not-an-int", "words": []},
                {"start": "nan", "end": 2.0, "id": 2, "words": []},
            ]
        }
    )

    assert len(transcript.segments) == 1
    assert transcript.segments[0].id is None
