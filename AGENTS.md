# AGENTS.md — Sermon Auto Editor

## Mission

Build a reliable local Windows desktop application for sermon/lecture editing.

The application must combine:
- waveform-precise cut boundaries,
- cough/throat-clear sound-event detection,
- speech protection,
- fast human review,
- non-destructive rendering.

The primary requirement is **preserving spoken content**.
A false deletion of a spoken word is substantially worse than leaving a cough.

## Target machine

- Windows 11 x64
- NVIDIA GeForce RTX 5060 Ti 16GB
- Blackwell, compute capability sm_120
- CUDA 12.8-compatible packages
- Native Windows execution
- NVIDIA NVENC/NVDEC when available
- software fallback must be explicit, never silent

## Non-negotiable rules

1. Never overwrite, rename, move, or delete the source video.
2. All edits are non-destructive timeline decisions before render.
3. AI/transcript models decide **what is suspicious**; waveform analysis decides **where the physical cut boundary is**.
4. Never AUTO_CUT an event that intersects protected speech.
5. Ambiguous events => REVIEW.
6. Speech-overlap events => REVIEW or KEEP.
7. Filler words, false starts, retakes, and long silence are REVIEW-only until separately validated.
8. Store detector scores, timestamps, model versions, boundary-refinement data, and reason codes.
9. Every automated decision must be undoable.
10. Rendering must preserve A/V sync.
11. Detect VFR inputs; do not assume CFR.
12. Do not silently fall back from GPU to CPU.
13. Never download or execute untrusted binaries automatically.
14. Core operation must not require cloud/API services.
15. Keep analysis adapters replaceable. Do not tightly couple the project to one ML package.

## Architecture

`Probe -> VFR Check -> Audio Extract -> Waveform Cache -> VAD -> faster-whisper ASR -> WhisperX Forced Alignment -> SED -> Transcript Intelligence -> Decision Engine -> Waveform Boundary Engine -> Timeline -> Fast Review -> Render -> Validate -> Export`

Recommended package layout:

```text
src/sermon_editor/
  app.py
  cli.py
  config.py
  diagnostics.py
  models/
    schemas.py
  media/
    ffmpeg.py
    probe.py
    vfr.py
    audio_extract.py
    preview_proxy.py
    render.py
    validate.py
  analysis/
    waveform.py
    vad.py
    asr.py
    alignment.py
    whisperx_worker.py
    sed.py
    fillers.py
    retakes.py
    features.py
  decision/
    policy.py
    boundaries.py
    merge.py
    protected_speech.py
  project/
    store.py
    timeline.py
    timestamp_map.py
  review/
    play_queue.py
    playback_rate.py
  export/
    srt.py
    xml.py
    chapters.py
  batch/
    jobs.py
  ui/
    main_window.py
    timeline_view.py
    preview.py
    waveform_view.py
    review_controls.py
    settings_dialog.py
  utils/
    logging.py
    paths.py
tests/
```

## Source-of-truth timeline

Example event:

```json
{
  "id": "uuid",
  "type": "cough",
  "raw_start": 123.450,
  "raw_end": 124.180,
  "refined_start": 123.486,
  "refined_end": 124.106,
  "confidence": 0.94,
  "speech_overlap_ratio": 0.0,
  "decision": "AUTO_CUT",
  "user_state": "PENDING",
  "reason_codes": [
    "HIGH_COUGH_SCORE",
    "NO_SPEECH_OVERLAP",
    "WAVEFORM_BOUNDARY_SNAPPED"
  ],
  "detector": "panns",
  "model_version": "recorded-at-runtime"
}
```

Decisions:
- `AUTO_CUT`
- `REVIEW`
- `KEEP`

User states:
- `PENDING`
- `APPROVED`
- `REJECTED`

User state overrides automatic decisions.

## Waveform Boundary Engine

This is a core component, not an optional enhancement.

Purpose:
- snap rough AI/STT timestamps to actual acoustic boundaries,
- avoid clipping consonants/breaths,
- refine cough/silence/filler/retake edits.

Requirements:
1. cache mono PCM waveform/features,
2. support 5–10 ms analysis hops,
3. compute local RMS/energy and optional spectral features,
4. search only within a bounded neighborhood around the candidate,
5. find stable low-energy/silence transition points,
6. respect VAD/ASR protected-speech guards,
7. preserve configurable pre/post padding,
8. store raw and refined boundaries,
9. if no safe waveform boundary exists => REVIEW.

Never snap a cut through a protected word just because energy is low.

## Detection policy

### Speech protection
Use:
- Silero VAD
- WhisperX-aligned word timestamps as the primary word timing source
- original faster-whisper word timestamps as the preserved fallback source

Protected speech is the UNION of VAD intervals and guarded primary word
intervals. If WhisperX is unavailable or fails, the union uses the preserved
faster-whisper intervals and records the fallback.

### Cough / throat clearing
Use a pretrained AudioSet-compatible SED adapter.
At minimum:
- Cough
- Throat clearing

Do not use amplitude alone as the cough classifier.

### Starting thresholds

Configurable defaults:
- cough candidate threshold: 0.65
- high confidence threshold: 0.85
- waveform hop: 0.010 s
- boundary search radius: 0.250 s
- pre padding: 0.08 s
- post padding: 0.12 s
- speech guard: 0.10 s
- maximum speech overlap for AUTO_CUT: 0.00 s
- neighbor merge gap: 0.20 s

## Silence policy

Silence detection uses waveform + VAD.
Do not use transcript gaps alone.

Starting defaults:
- candidate non-speech >= 2.5 s
- keep at least 0.35 s natural pause around cut
- long-silence automatic removal OFF initially
- REVIEW-only until calibrated

## Filler/custom phrase policy

Post-MVP candidate types:
- Korean filler words such as `어`, `음`
- configurable user phrase list
- repeated word
- repeated short phrase

Rules:
- transcript proposes a candidate,
- waveform refines boundaries,
- protected-speech rules still apply,
- REVIEW-only by default.

Never blindly delete all occurrences of a configured word.

## False-start / retake policy

Detect local transcript patterns where:
- a partial phrase is followed quickly by a restart,
- adjacent phrases have high lexical similarity,
- the latter appears to be the completed version.

Retakes are REVIEW-only until an evaluation dataset demonstrates safe behavior.

## ASR and alignment

Primary ASR:
- faster-whisper
- `large-v3`
- GPU `float16`

Default alignment:
- faster-whisper `large-v3` generates the transcript first,
- WhisperX forced alignment is the default word-alignment backend,
- WhisperX aligned timings are primary; original ASR timings are preserved separately,
- record alignment confidence, status, model/version, and fallback error,
- alignment failure must not block basic ASR when `required: false` and
  `fallback_to_asr_timestamps: true`,
- explicit `required: true` or disabled fallback is a hard dependency gate.

WhisperX must never decide the physical cut boundary. Protected speech is built
from VAD plus guarded aligned/fallback word intervals, and the Waveform
Boundary Engine alone refines final cut boundaries. Keep adapters replaceable and
use the prevalidated target CUDA/PyTorch environment; do not silently replace it.
If WhisperX must live in a separate validated environment, set
`alignment.python_path`; the adapter invokes the local-only worker in a
subprocess and keeps the main faster-whisper/VAD/SED environment unchanged.

## VFR handling

ffprobe must inspect:
- avg_frame_rate
- r_frame_rate
- timestamps/time_base where practical

If VFR is detected:
1. warn in UI,
2. create a CFR preview proxy if required for stable seeking,
3. retain original time-based edit coordinates,
4. render using timestamp-aware filters,
5. output CFR by default using a selected target FPS derived from source,
6. validate output A/V sync.

Never overwrite source with a CFR conversion.

## Fast Review UX

Required review modes:
- normal playback
- `CUT_CANDIDATES_ONLY`
- `REVIEW_ONLY`
- optionally `KEPT_ONLY`

Playback rates:
- 1.0x
- 1.5x
- 2.0x
- 3.0x
- 4.0x

Candidate-only review:
- play configurable context before/after event,
- jump directly to next candidate,
- show decision/confidence/reason,
- allow keyboard approve/reject,
- preserve source timeline location.

## Rendering

Default:
- MP4
- H.264 NVENC (`h264_nvenc`)
- AAC
- preserve resolution
- stable output CFR when needed

Optional:
- HEVC NVENC
- AV1 NVENC

Rendering:
1. approved removals -> KEEP ranges,
2. trim audio/video consistently,
3. concatenate KEEP ranges,
4. use short audio fades to avoid clicks,
5. no video crossfade by default,
6. validate duration and sync.

Do not use stream copy for arbitrary exact edits.

## Exports

Required/near-term:
- source SRT
- edited SRT
- timeline JSON
- YouTube chapter TXT/CSV/JSON
- XML export adapter for Premiere/DaVinci workflows

XML requirements:
- keep source media references
- represent KEEP/cut timeline accurately
- add integration tests against documented sample XML
- do not claim editor compatibility without a fixture/import test

## Batch mode

Batch processing initially means:
- scan selected files/folder,
- create one project per video,
- run analysis jobs sequentially by default,
- avoid multiple heavyweight GPU models simultaneously,
- stop/cancel safely,
- do not auto-render by default.

## UI requirements

Main window:
- source/project controls
- diagnostics
- video preview
- waveform view
- event table
- review-mode controls
- playback-rate controls
- approve/reject
- approve all safe
- render
- export
- batch analyze

Useful keyboard shortcuts are required for review speed.

## Persistence

Example:

```text
MyVideo.sermonedit/
  project.json
  config.json
  analysis/
    probe.json
    waveform.json
    vad.json
    transcript.json
    alignment.json
    sed_events.json
    transcript_events.json
    timeline.json
  cache/
    analysis.wav
    preview_proxy.mp4
  logs/
  exports/
```

Project must be resumable.

## Testing

Required:
- source never modified
- VFR detection
- waveform boundary refinement
- boundary snap never crosses protected speech
- overlap calculation
- AUTO_CUT impossible with speech overlap
- user override wins
- KEEP ranges valid
- timestamp mapping
- candidate-only play queue
- playback-rate state
- subtitle retiming
- chapter timestamp generation
- XML serialization
- batch job state
- render command generation
- A/V output duration sanity
- ffmpeg failure surfaced
- GPU diagnostics parsed

Create synthetic WAV/video fixtures programmatically where possible.

## Quality gate

Before claiming a phase complete:
1. unit tests,
2. integration tests,
3. configured lint/type checks,
4. short E2E,
5. update `STATUS.md`,
6. document what remains.

Do not mark TODO stubs as complete.
Do not delete tests merely to pass the suite.
