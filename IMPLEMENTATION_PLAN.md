# Implementation Plan — v2

## Phase 0 — Repository and diagnostics

Deliver:
- project skeleton
- logging/config
- FFmpeg/ffprobe discovery
- GPU/PyTorch/CUDA/CTranslate2 diagnostics
- CUDA FP16 smoke test
- NVENC detection
- pytest

Gate:
- RTX 5060 Ti / sm_120 visible
- CUDA works
- NVENC visible
- tests pass

## Phase 1 — Project, probe, VFR safety

Deliver:
- source open
- source checksum
- `.sermonedit` project
- ffprobe metadata
- CFR/VFR classification
- optional CFR preview proxy plan
- project save/load
- analysis audio extraction

Gate:
- source checksum unchanged
- VFR fixture correctly detected
- project resumes

## Phase 2 — Waveform engine

Deliver:
- waveform/PCM cache
- 10 ms feature grid
- low-energy interval detection
- boundary search API
- waveform boundary snap
- synthetic tests

Gate:
- boundaries refine repeatably
- no boundary crosses protected intervals in tests

## Phase 3 — VAD + ASR

Deliver:
- Silero VAD
- faster-whisper large-v3
- Korean transcript
- word timestamps
- source SRT
- cache

Gate:
- real GPU transcription
- cached reload

## Phase 4 — Default WhisperX forced alignment

Deliver:
- generic replaceable alignment interface
- WhisperX forced-alignment adapter as the default backend after ASR
- original faster-whisper word timestamps preserved separately
- aligned word timings used as the primary timing source
- alignment confidence/status/backend/model/version persistence
- VAD UNION guarded aligned word intervals for protected speech
- Waveform Boundary Engine remains the only final cut-boundary authority
- non-fatal fallback to faster-whisper timestamps by default
- optional `alignment.python_path` subprocess bridge for a separately validated
  WhisperX/PyTorch environment

Gate:
- default config is `enabled: true`, `backend: whisperx`, `required: false`,
  `fallback_to_asr_timestamps: true`
- a WhisperX runtime/model failure is visible in logs, CLI, and UI and does not
  stop analysis under the default policy
- strict mode (`required: true` or fallback disabled) is an explicit hard gate
- package install/runtime does not silently replace the verified CUDA stack

## Phase 5 — Cough/throat-clear SED

Deliver:
- PANNs/AudioSet adapter
- Cough / Throat clearing mapping
- frame scores
- event aggregation

Gate:
- cough samples produce candidates
- ordinary speech false positives are manageable

## Phase 6 — Protected speech + decision engine

Deliver:
- union of VAD and guarded word intervals
- overlap calculations
- waveform-refined candidate cuts
- AUTO_CUT / REVIEW / KEEP
- reason codes

Critical gate:
`AUTO_CUT` impossible when protected speech overlap > 0.

## Phase 7 — Fast Review UI

Deliver:
- preview
- waveform view
- event list
- candidate context playback
- modes:
  - ALL
  - CUT_CANDIDATES_ONLY
  - REVIEW_ONLY
- 1x / 1.5x / 2x / 3x / 4x
- previous/next
- approve/reject
- batch approve safe
- keyboard shortcuts

Gate:
- user can inspect only proposed cuts without watching entire sermon

## Phase 8 — Rendering + VFR-safe validation

Deliver:
- KEEP range builder
- timestamp mapping
- H.264 NVENC render
- audio fades
- VFR-safe output path
- progress/cancel
- A/V validation

Gate:
- duration matches expected
- sync remains valid
- source checksum unchanged

## Phase 9 — Edited subtitles

Deliver:
- map source words/segments to edited time
- drop content inside approved removals
- edited SRT

## Phase 10 — Long silence

Deliver:
- waveform + VAD silence candidates
- natural pause preservation
- REVIEW-only default

## Phase 11 — Filler/custom phrase

Deliver:
- Korean filler candidate detector
- user phrase list
- repeated word/phrase candidates
- waveform boundary refinement
- REVIEW-only

## Phase 12 — False start / retake

Deliver:
- transcript local-similarity detector
- restart candidate scoring
- waveform refinement
- REVIEW-only

Gate:
- no automatic deletion

## Phase 13 — Editor XML export

Deliver:
- XML export adapter
- Premiere/DaVinci target workflow
- source media linkage
- KEEP-range sequence serialization
- frame-rate tests
- path escaping tests
- manual import validation fixture

Do not claim compatibility until manual import succeeds.

## Phase 14 — Batch analysis

Deliver:
- folder/multi-file queue
- sequential GPU-heavy processing
- per-file progress/error state
- cancel/resume
- auto-render OFF

## Phase 15 — YouTube chapters

Deliver:
- chapter candidate generator from transcript
- minimum-spacing rules
- sentence-start snapping
- edit UI
- source/edited timestamp support
- TXT/CSV/JSON export

## Phase 16 — Packaging

Deliver:
- Windows launcher
- first-run diagnostics
- local model cache
- packaging assessment
- no bundled driver/CUDA installer

## Phase 17 — Calibration

Evaluation set:
- clean speech
- cough between words
- cough over speech
- throat clear
- audience cough
- mic bump
- laughter/sneeze
- long silence
- filler
- retake
- VFR sample

Measure:
- detection precision/recall
- boundary error
- false AUTO_CUT count
- damaged speech count
- analysis/render realtime factors

Primary metric:
**false speech deletion by AUTO_CUT = 0**
