from __future__ import annotations

import json
import math
import struct
import wave
from dataclasses import replace

from sermon_editor.analysis.alignment import AlignmentResult, IdentityAlignmentAdapter
from sermon_editor.analysis.asr import Transcript, TranscriptSegment, TranscriptWord
from sermon_editor.analysis.pipeline import AnalysisPipeline, _alignment_from_config
from sermon_editor.analysis.sed import JSONFrameScoreAdapter
from sermon_editor.config import default_config
from sermon_editor.analysis.vad import StaticVADAdapter
from sermon_editor.media.probe import probe_payload
from sermon_editor.project.store import ProjectStore
from sermon_editor.review.session import ReviewSession


def _write_wav(path) -> None:
    values = []
    for index in range(300):
        value = int(0.3 * 32767 * math.sin(index * 0.8)) if 100 <= index < 130 else 0
        values.append(value)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(1_000)
        handle.writeframes(struct.pack("<" + "h" * len(values), *values))


class FakeASR:
    def transcribe(self, audio_path):
        return Transcript(
            segments=(
                TranscriptSegment(
                    text="말씀",
                    start=0.5,
                    end=0.8,
                    words=(TranscriptWord("말씀", 0.5, 0.8, 0.99),),
                ),
            ),
            language="ko",
            backend="fake",
            model="fixture",
            compute_type="float16",
            device="cuda",
        )


class CountingAlignment:
    def __init__(self, fingerprint: str):
        self.fingerprint = fingerprint
        self.calls = 0

    def cache_fingerprint(self) -> str:
        return self.fingerprint

    def align(self, audio_path, transcript):
        self.calls += 1
        return AlignmentResult(
            transcript=replace(
                transcript,
                alignment_status="ALIGNED",
                alignment_backend="fixture-aligner",
                alignment_fingerprint=self.fingerprint,
            ),
            status="PASS",
            backend="fixture-aligner",
            model_version="fixture-v1",
        )


class FallbackCountingAlignment:
    def __init__(self, fingerprint: str = "whisperx:fixture"):
        self.fingerprint = fingerprint
        self.calls = 0

    def cache_fingerprint(self) -> str:
        return self.fingerprint

    def align(self, audio_path, transcript):
        del audio_path
        self.calls += 1
        return AlignmentResult(
            transcript=replace(
                transcript,
                alignment_status="ASR_FALLBACK",
                alignment_backend="whisperx-unavailable",
                alignment_fingerprint=self.fingerprint,
                alignment_model_version="whisperx-fixture",
                alignment_confidence=0.0,
            ),
            status="UNAVAILABLE",
            backend="whisperx",
            model_version="whisperx-fixture",
            confidence=0.0,
            error="fixture alignment unavailable",
        )


def test_pipeline_persists_timeline_and_protects_asr_word(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    probe = probe_payload(
        {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
    )
    store = ProjectStore.create(source, probe=probe)
    audio = store.cache_dir / "analysis.wav"
    _write_wav(audio)
    scores = tmp_path / "scores.json"
    scores.write_text(
        json.dumps(
            {
                "frames": [
                    {"label": "Cough", "start": 0.10, "end": 0.13, "score": 0.95},
                ]
            }
        ),
        encoding="utf-8",
    )
    pipeline = AnalysisPipeline(
        vad=StaticVADAdapter(((0.48, 0.9),)),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
    )
    artifacts = pipeline.run(store)
    assert artifacts.timeline_path.endswith("timeline.json")
    assert (store.analysis_dir / "alignment.json").is_file()
    assert (store.analysis_dir / "transcript_events.json").is_file()
    timeline = json.loads((store.analysis_dir / "timeline.json").read_text(encoding="utf-8"))
    assert timeline["events"][0]["decision"] == "AUTO_CUT"
    assert timeline["events"][0]["effective_remove"] is True
    assert timeline["protected_speech"] == [[0.4, 0.9]]
    event_id = timeline["events"][0]["event"]["id"]
    ReviewSession.load(store).reject(event_id)
    pipeline.run(store)
    reloaded = json.loads((store.analysis_dir / "timeline.json").read_text(encoding="utf-8"))
    assert reloaded["events"][0]["event"]["user_state"] == "REJECTED"
    assert reloaded["events"][0]["effective_remove"] is False
    assert "USER_REJECTED" in reloaded["events"][0]["reason_codes"]


def test_default_alignment_is_whisperx_with_nonfatal_fallback_and_audit_record(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    probe = probe_payload(
        {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
    )
    store = ProjectStore.create(source, probe=probe)
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    assert _alignment_from_config(default_config()).__class__.__name__ == "WhisperXAlignmentAdapter"
    artifacts = AnalysisPipeline(
        vad=StaticVADAdapter(((0.48, 0.9),)),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
    ).run(store)

    alignment = json.loads((store.analysis_dir / "alignment.json").read_text(encoding="utf-8"))
    transcript = Transcript.load(store.analysis_dir / "transcript.json")
    timeline = json.loads((store.analysis_dir / "timeline.json").read_text(encoding="utf-8"))
    assert alignment["requested_backend"] == "whisperx"
    assert alignment["fallback_used"] is True
    assert alignment["word_timestamp_source"] == "faster-whisper"
    assert alignment["status"] == "UNAVAILABLE"
    assert transcript.asr_words[0].start == 0.5
    assert timeline["protected_speech_sources"] == ["vad", "faster_whisper_asr_word_intervals"]
    assert timeline["boundary_authority"] == "waveform_boundary_engine"
    assert artifacts.protected_speech
    alignment_log = (store.logs_dir / "alignment.log").read_text(encoding="utf-8")
    assert '"status": "UNAVAILABLE"' in alignment_log
    assert '"fallback_used": true' in alignment_log
    assert "No module named 'whisperx'" in alignment_log


def test_pipeline_reuses_persisted_vad_asr_and_sed_caches(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    probe = probe_payload(
        {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
    )
    store = ProjectStore.create(source, probe=probe)
    audio = store.cache_dir / "analysis.wav"
    _write_wav(audio)

    first = AnalysisPipeline(
        vad=StaticVADAdapter(((0.0, 0.05),)),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(tmp_path / "scores.json"),
        alignment=IdentityAlignmentAdapter(),
    )
    (tmp_path / "scores.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    first.run(store)
    second = AnalysisPipeline(
        vad=object(),
        asr=object(),
        sed=object(),
        alignment=IdentityAlignmentAdapter(),
    )
    second.run(store)


def test_malformed_vad_cache_is_rebuilt_before_decision(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    (store.analysis_dir / "vad.json").write_text(
        json.dumps(
            {
                "backend": "silero",
                "model_version": "silero-runtime",
                "intervals": [[0.2, float("nan")]],
            }
        ),
        encoding="utf-8",
    )
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    class CountingVAD(StaticVADAdapter):
        calls = 0

        def run(self, audio_path):
            self.calls += 1
            return super().run(audio_path)

    vad = CountingVAD(((0.0, 0.05),))
    AnalysisPipeline(
        vad=vad,
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
    ).run(store)

    assert vad.calls == 1
    cached = json.loads((store.analysis_dir / "vad.json").read_text(encoding="utf-8"))
    assert cached["intervals"] == [[0.0, 0.05]]


def test_analysis_cache_is_invalidated_when_analysis_audio_changes(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    audio = store.cache_dir / "analysis.wav"
    _write_wav(audio)
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    first = AnalysisPipeline(
        vad=StaticVADAdapter(((0.0, 0.05),)),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
    )
    first.run(store)
    original = audio.read_bytes()
    audio.write_bytes(original[:120] + bytes([original[120] ^ 1]) + original[121:])

    class CountingVAD(StaticVADAdapter):
        calls = 0

        def run(self, audio_path):
            self.calls += 1
            return super().run(audio_path)

    class CountingASR(FakeASR):
        calls = 0

        def transcribe(self, audio_path):
            self.calls += 1
            return super().transcribe(audio_path)

    vad = CountingVAD(((0.0, 0.05),))
    asr = CountingASR()
    second = AnalysisPipeline(
        vad=vad,
        asr=asr,
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
    )
    second.run(store)
    assert vad.calls == 1
    assert asr.calls == 1
    assert json.loads((store.analysis_dir / "vad.json").read_text(encoding="utf-8"))["source_audio_sha256"]


def test_asr_cache_is_invalidated_when_asr_config_changes(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    class CountingASR(FakeASR):
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, audio_path):
            self.calls += 1
            return super().transcribe(audio_path)

    first_asr = CountingASR()
    AnalysisPipeline(
        vad=StaticVADAdapter(()),
        asr=first_asr,
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
    ).run(store)
    changed_config = replace(
        default_config(),
        asr=replace(default_config().asr, beam_size=default_config().asr.beam_size + 1),
    )
    second_asr = CountingASR()
    AnalysisPipeline(
        vad=object(),
        asr=second_asr,
        sed=object(),
        alignment=IdentityAlignmentAdapter(),
        config=changed_config,
    ).run(store)

    assert first_asr.calls == 1
    assert second_asr.calls == 1
    cached = json.loads((store.analysis_dir / "transcript.json").read_text(encoding="utf-8"))
    assert cached["config_fingerprint"]


def test_pipeline_can_enable_review_only_long_silence_candidates(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")
    config = replace(
        default_config(),
        decision=replace(default_config().decision, long_silence_enabled=True),
        silence=replace(
            default_config().silence,
            min_candidate_seconds=0.1,
            preserve_before_seconds=0.0,
            preserve_after_seconds=0.0,
        ),
    )
    artifacts = AnalysisPipeline(
        vad=StaticVADAdapter(()),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=IdentityAlignmentAdapter(),
        config=config,
    ).run(store)
    assert artifacts.events
    assert all(event.event.type == "long_silence" for event in artifacts.events)
    assert all(event.decision.value == "REVIEW" for event in artifacts.events)


def test_json_sed_cache_invalidates_when_score_file_changes(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    def run() -> tuple:
        return AnalysisPipeline(
            vad=StaticVADAdapter(()),
            asr=FakeASR(),
            sed=JSONFrameScoreAdapter(scores),
            alignment=IdentityAlignmentAdapter(),
        ).run(store).events

    assert run() == ()
    scores.write_text(
        json.dumps({"frames": [{"label": "Cough", "start": 0.1, "end": 0.2, "score": 0.99}]}),
        encoding="utf-8",
    )
    events = run()
    assert len(events) == 1
    assert events[0].event.type == "cough"


def test_alignment_cache_reexecutes_when_selected_backend_changes(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    first_alignment = CountingAlignment("fixture:v1")
    AnalysisPipeline(
        vad=StaticVADAdapter(()),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=first_alignment,
    ).run(store)
    assert first_alignment.calls == 1
    cached = Transcript.load(store.analysis_dir / "transcript.json")
    assert cached.alignment_fingerprint == "fixture:v1"

    same_alignment = CountingAlignment("fixture:v1")
    AnalysisPipeline(
        vad=object(), asr=object(), sed=object(), alignment=same_alignment
    ).run(store)
    assert same_alignment.calls == 0

    changed_alignment = CountingAlignment("fixture:v2")
    AnalysisPipeline(
        vad=object(), asr=object(), sed=object(), alignment=changed_alignment
    ).run(store)
    assert changed_alignment.calls == 1


def test_whisperx_fallback_is_retried_without_rerunning_heavy_caches(tmp_path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    store = ProjectStore.create(
        source,
        probe=probe_payload(
            {"format": {"format_name": "mp4", "duration": "0.3"}, "streams": []}, source
        ),
    )
    _write_wav(store.cache_dir / "analysis.wav")
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"frames": []}), encoding="utf-8")

    first_alignment = FallbackCountingAlignment()
    AnalysisPipeline(
        vad=StaticVADAdapter(()),
        asr=FakeASR(),
        sed=JSONFrameScoreAdapter(scores),
        alignment=first_alignment,
    ).run(store)
    assert first_alignment.calls == 1

    second_alignment = FallbackCountingAlignment()
    AnalysisPipeline(
        vad=object(),
        asr=object(),
        sed=object(),
        alignment=second_alignment,
    ).run(store)
    assert second_alignment.calls == 1
