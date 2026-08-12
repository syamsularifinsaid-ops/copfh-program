# Codex Master Prompt — Sermon Auto Editor v2

먼저 아래 파일을 읽고 구현 사양으로 사용한다.

1. `AGENTS.md`
2. `SPEC.md`
3. `ARCHITECTURE.md`
4. `IMPLEMENTATION_PLAN.md`
5. `DECISION_POLICY.md`
6. `TIMEBOLT_INTEGRATION.md`
7. `MODEL_NOTES.md`
8. `config.example.yaml`

## 목표

Windows 11 + NVIDIA RTX 5060 Ti 16GB에서 로컬 실행되는 설교/강의 자동
편집기를 구현하고, 각 Phase의 구현·테스트·실제 미디어 검증 증거를
`STATUS.md`에 남긴다.

핵심 원칙은 다음과 같다.

> AI/STT는 후보를 찾고, WhisperX 또는 faster-whisper는 단어 시간을
> 제공하며, VAD와 word guard가 발화를 보호한다. 실제 물리적 컷 경계는
> Waveform Boundary Engine만 결정한다.

## 현재 기본 파이프라인

```text
Video
-> ffprobe / VFR check
-> analysis audio
-> waveform feature cache
-> Silero VAD
-> faster-whisper large-v3 transcript + original word timestamps
-> WhisperX forced alignment (default; non-fatal fallback)
-> cough/throat-clear SED
-> protected speech = VAD UNION guarded aligned/fallback words
-> waveform boundary refinement
-> AUTO_CUT / REVIEW / KEEP
-> candidate-only fast review
-> user approval
-> KEEP ranges
-> NVENC render
-> validation
-> SRT/XML/Chapter export
```

WhisperX 기본 설정은 다음과 같다.

```yaml
alignment:
  enabled: true
  backend: whisperx
  required: false
  fallback_to_asr_timestamps: true
```

WhisperX aligned timings are the primary word-timing stream when alignment
passes. The original faster-whisper timestamps remain separately persisted.
Missing packages, local model failures, unsupported APIs, and alignment errors
must be visible in logs/UI/project metadata and must use the faster-whisper
timestamp fallback when the non-fatal default policy is active. No model,
NLTK data, driver, or binary may be downloaded automatically.

WhisperX never decides a physical cut boundary. The Waveform Boundary Engine
and protected-speech gate remain authoritative.

## Quality gates

- Never overwrite, rename, move, or delete the source video.
- Preserve source path, size, and SHA-256 across all stages.
- Never make `AUTO_CUT` when raw or refined protected-speech overlap is nonzero.
- Cough/throat-clear are the only initial AUTO_CUT-eligible event types.
- Silence, filler, custom phrase, repeat, false-start, and retake candidates are
  REVIEW-only until a labeled evaluation set proves otherwise.
- AI/STT timestamps must pass waveform refinement before being rendered.
- VFR must be detected and rendered through an explicit CFR-safe path when
  configured; never assume CFR.
- GPU failure must be explicit; no silent CPU fallback.
- Every decision must be undoable and persisted with reason codes.
- Render must preserve audio/video streams, duration tolerance, and A/V sync.
- Do not claim Premiere/DaVinci compatibility until a manual import is tested.

## Autonomous implementation workflow

Phase 0 diagnostics and repository setup are complete. The old one-time
instruction to stop after Phase 0 is obsolete.

For every incomplete Phase in `IMPLEMENTATION_PLAN.md`:

1. Read its specification and current implementation.
2. Preserve working code and make the smallest coherent change.
3. Add or update unit and integration tests with the change.
4. Run the Phase tests and the strongest available E2E check.
5. Diagnose and fix failures before proceeding.
6. Record commands, results, performance/GPU information, known issues, and
   the next Phase in `STATUS.md`.
7. Continue to the next Phase without asking whether to proceed.

Do not treat TODOs, mocks, placeholders, a process exit code, or a package
installation as completion. Completion requires evidence from the requested
artifact or runtime state.

## External validation boundaries

The agent may continue implementation and local verification autonomously.
The following remain explicit human/external gates:

- listening/watching the final user-owned render;
- representative user-domain labeled detection and speech-protection data;
- importing XML into the specific installed Premiere Pro/DaVinci Resolve
  versions.

These gates must be reported as pending rather than silently substituted with
parser checks or synthetic fixtures.

## Completion report

Report:

- implemented phases and changed files;
- commands and test results;
- GPU/CUDA/FFmpeg/NVENC evidence;
- real-media E2E outputs and measured timings;
- source checksum and validation results;
- known issues and remaining external gates.

