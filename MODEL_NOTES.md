# Model and Runtime Notes — v2

## RTX 5060 Ti 16GB

Target:
- NVIDIA Blackwell
- 16GB VRAM
- compute capability 12.0
- NVENC available

Use sequential model lifecycle until measured VRAM supports safe concurrency.

## ASR

Preferred:
- faster-whisper
- large-v3
- CUDA
- float16

Reasons:
- strong multilingual/Korean capability
- word timestamp support
- CTranslate2 backend

## Default WhisperX alignment

WhisperX is the default word-alignment adapter after faster-whisper transcript
generation. It is not allowed to become a physical cut-boundary authority.

Purpose:
- produce precise word-level timing with forced alignment,
- improve the timing input to protected-speech construction and transcript
  candidate review,
- leave final boundary selection to the Waveform Boundary Engine.

Rules:
- use WhisperX-aligned word timings as the primary stream when alignment passes,
- preserve original faster-whisper timestamps as a separate ASR snapshot,
- record alignment confidence, status, backend, model, version, and errors,
- default runtime failures are non-fatal and fall back to the ASR snapshot,
- `required: true` or disabled fallback is an explicit hard gate,
- never let installation silently replace a known-good CUDA/PyTorch stack,
- keep model and NLTK resources local-only; do not download during analysis.
- when the app and WhisperX need separate CUDA/PyTorch environments, configure
  `alignment.python_path` with the validated environment's `python.exe`; the
  isolated worker returns JSON and exits before the next GPU-heavy stage.

For Korean, the configured runtime's default alignment model is recorded with
the project so a later review can distinguish model/runtime changes.

WhisperX/package compatibility changes over time; runtime diagnostics and integration tests
take precedence over assumptions in this document.

## VAD

Preferred:
- Silero VAD on CPU

VAD is a speech-safety signal.

## Cough detector

Preferred first implementation:
- PANNs-compatible AudioSet detector
- target labels: Cough / Throat clearing
- temporal/framewise candidates

Keep adapter replaceable for later fine-tuning.

## Waveform engine

This is as important as the ML models.

Use waveform features for:
- silence detection
- actual acoustic boundary placement
- timeline waveform display
- cut safety margin estimation

Default precision target:
- 10 ms analysis hop
- finer local refinement allowed internally

Do not infer cough class from energy alone.

## Transcript intelligence

Post-MVP:
- filler candidates
- custom removable phrase candidates
- repeated words/phrases
- false starts
- retakes

Keep REVIEW-only until calibrated.

## Rendering

FFmpeg:
- H.264 NVENC default
- HEVC/AV1 optional

For VFR:
- preserve source edit timestamps,
- use stable seeking/preview strategy,
- normalize output to CFR when configured,
- validate synchronization.

## Calibration set

Create user-owned evaluation clips for:
- clean speech
- cough between words
- cough overlapping speech
- throat clear
- audience cough
- microphone bump
- plosive
- laughter
- sneeze
- long silence
- filler
- restart/retake
- VFR phone/video sample

Primary safety metric:
`AUTO_CUT speech damage == 0` on validation set.
