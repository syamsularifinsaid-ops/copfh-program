# Product Specification — v2

## 1. Product

**Sermon Auto Editor**

A local Windows editor for sermon/lecture recordings focused on:
- cough/throat-clear removal,
- silence cleanup,
- fast review,
- speech-safe cuts,
- waveform-accurate boundaries.

## 2. Product thesis

AI/transcription is good at identifying *what* may need editing.
Waveform analysis is better suited to deciding *where* a cut should occur.

Therefore:
- AI generates candidates,
- waveform refines physical boundaries,
- speech-protection rules gate automation,
- human review remains available.

## 3. Primary use case

Single-camera sermon/lecture:
- one primary speaker,
- mostly continuous speech,
- occasional cough/throat clearing,
- dead air,
- occasional filler/restart,
- local Windows media,
- RTX 5060 Ti 16GB.

## 4. User flow

1. Open video or folder.
2. Run diagnostics.
3. Probe source and detect VFR/CFR.
4. Extract analysis audio.
5. Build waveform feature cache.
6. Run VAD.
7. Run faster-whisper.
8. Run WhisperX forced alignment by default after the faster-whisper transcript;
   if it fails, retain the original faster-whisper timestamps under the
   configured non-fatal fallback policy.
9. Run cough/throat-clear detector.
10. Generate silence/filler/retake candidates as enabled.
11. Build protected-speech intervals.
12. Refine candidate boundaries against waveform.
13. Classify AUTO_CUT / REVIEW / KEEP.
14. Present fast-review UI.
15. User approves/rejects.
16. Build KEEP ranges.
17. Render.
18. Validate.
19. Export SRT/XML/chapters as selected.

## 5. Functional requirements

### FR-001 Input
Accept MP4, MOV, MKV, M4V.

### FR-002 Probe and VFR
Use ffprobe to collect:
- duration
- codecs
- resolution
- audio streams
- avg_frame_rate
- r_frame_rate
- time_base
- rotation/color metadata where practical

Classify input as CFR/VFR/UNKNOWN.

### FR-003 Analysis audio
Extract mono PCM without modifying source.

### FR-004 Waveform feature cache
Create feature data at 5–10 ms granularity suitable for:
- silence transitions
- boundary snapping
- waveform UI
- local preview calculations

### FR-005 VAD
Produce speech intervals.

### FR-006 ASR
Produce Korean-capable transcript with word timestamps.

### FR-007 Default word alignment
Use faster-whisper `large-v3` for transcript generation and WhisperX as the
default forced-alignment backend. WhisperX word timings are the primary timing
source when available; preserve the original faster-whisper timestamps as a
separate audit/fallback stream. Persist alignment confidence, status,
model/version, backend, and any fallback error.

The default policy is `enabled: true`, `backend: whisperx`, `required: false`,
and `fallback_to_asr_timestamps: true`. A runtime failure therefore continues
with faster-whisper timings and is visible in the UI and logs. `required: true`
or disabled fallback may stop analysis explicitly.

When the application and WhisperX require separate validated PyTorch stacks,
`alignment.python_path` may point to that environment's `python.exe`. The
application then uses an isolated local-only worker; it never downloads models,
does not import the second stack into the parent process, and records the worker
runtime in the alignment fingerprint/version metadata.

### FR-008 SED
Detect at least:
- cough
- throat clearing

### FR-009 Silence candidates
Detect long non-speech intervals using waveform + VAD.
Default REVIEW-only.

### FR-010 Transcript intelligence
Support candidate detection for:
- fillers
- user-configured removable phrases
- repeated word/phrase
- false start
- retake

Default REVIEW-only.

### FR-011 Protected speech
Union:
- VAD speech intervals
- WhisperX-aligned word intervals + guard, or preserved faster-whisper word
  intervals + guard when alignment falls back

No AUTO_CUT may intersect this union.

### FR-012 Waveform boundary refinement
Each removable candidate receives:
- raw bounds
- proposed padded bounds
- waveform-refined bounds
- refinement confidence/status

If no safe boundary can be found, demote to REVIEW.

WhisperX never directly chooses a physical cut boundary. Every final boundary
must be selected by the Waveform Boundary Engine after protected-speech checks.

### FR-013 Decision engine
Calculate:
- confidence
- VAD overlap
- word overlap
- quiet margin
- refined boundaries
- duration/risk
- decision/reason codes

### FR-014 Review modes
User can select:
- all
- delete candidates only
- review-needed only
- optional kept-only

### FR-015 Review playback rate
1x / 1.5x / 2x / 3x / 4x.

### FR-016 Candidate playback
Play configurable context around candidate and jump to next automatically.

### FR-017 User actions
- approve
- reject
- reset to automatic
- approve all safe

Keyboard shortcuts required.

### FR-018 Render
Only effective approved removals are removed.
Never alter source.

### FR-019 VFR-safe output
For VFR source:
- maintain time-based edits,
- optionally use preview CFR proxy,
- produce stable output CFR by default,
- validate A/V sync.

### FR-020 Subtitle
Export:
- source-timeline SRT
- edited-timeline SRT

### FR-021 XML export
Provide editor-timeline export adapter.
Initial targets:
- Premiere-compatible XML workflow
- DaVinci Resolve-compatible XML workflow

Compatibility claims require fixture/import validation.

### FR-022 Chapters
Generate YouTube chapter candidates from transcript.
User can edit names/timestamps before export.

Export:
- TXT
- CSV
- JSON

### FR-023 Batch
Allow folder/multi-file analysis.
One project per input.
Sequential GPU-heavy jobs by default.
Auto-render OFF by default.

### FR-024 Resume
Analysis survives restart and caches are versioned.

## 6. Automatic cut criteria

AUTO_CUT only if ALL:
- event type is allowed for auto cut,
- score >= high threshold,
- no raw event overlap with protected speech,
- refined cut has no protected speech overlap,
- waveform boundary refinement succeeded,
- cut duration <= configured max,
- resulting timeline remains valid.

Otherwise REVIEW or KEEP.

## 7. Event classes

### Cough / throat clear
Auto-cut eligible after safety checks.

### Long silence
REVIEW-only initially.

### Fillers / custom phrases
REVIEW-only initially.

### False start / retake
REVIEW-only initially.

## 8. Timestamp model

Keep:
- source timestamp
- refined source timestamp
- edited timestamp mapping

Never destructively rewrite later source timestamps after each cut.

## 9. Output

Default:
- MP4 / H.264 NVENC / AAC

Optional:
- HEVC NVENC
- AV1 NVENC

Exports:
- SRT
- XML
- chapter files
- project/timeline JSON

## 10. Acceptance criteria

MVP/first production-worthy build:
1. analyze a real 10+ minute sermon end-to-end,
2. detect cough candidates,
3. waveform-refine their bounds,
4. never auto-remove protected speech in validation set,
5. fast-review only candidates at up to 4x,
6. render synchronized output,
7. source checksum unchanged,
8. reopen project without re-ASR,
9. export edited SRT,
10. detect VFR and handle safely.

Primary metric:
**false speech deletion by AUTO_CUT = 0 on validation set.**
