# TimeBolt-inspired Integration Notes

This file records which useful product ideas are intentionally included in Sermon Auto Editor.

It is a feature-design reference, not an instruction to copy proprietary code, UI assets, names,
or implementation details.

## Adopted concepts

### 1. Waveform-first physical cut boundaries
Status: REQUIRED

Use AI/STT to identify candidate content, then remap/refine candidate boundaries against
the waveform. This is central to this project's safety strategy.

Our implementation adds an extra gate:
- VAD + ASR/alignment protected speech
- no automatic cut through protected speech

### 2. Silence detection with precise padding control
Status: INCLUDED

Use waveform + VAD.
Expose:
- silence threshold/criteria
- minimum candidate duration
- left/right natural-pause preservation
- boundary padding

Initial automatic silence removal remains OFF.

### 3. Fast review of only proposed removals
Status: INCLUDED

Modes:
- all
- cut candidates only
- review only

Allow rapid approve/reject without watching the full recording.

### 4. Faster review playback
Status: INCLUDED

Rates:
- 1x
- 1.5x
- 2x
- 3x
- 4x

### 5. Transcript intelligence
Status: INCLUDED POST-MVP

Candidate detection:
- filler
- custom phrase
- repeated word
- repeated phrase
- false start
- retake

Our safety difference:
- REVIEW-only initially
- waveform refines boundaries
- protected speech guard remains active

### 6. Bring-your-own alignment/transcript adapter
Status: INCLUDED AS ARCHITECTURE

Primary ASR remains faster-whisper.
WhisperX forced alignment is the default word-alignment stage after ASR;
original faster-whisper timestamps remain preserved as the fallback stream.
Future adapters may import external transcript JSON.

The default runtime policy is non-fatal: record WhisperX status, confidence,
model/version, and any fallback error, then continue with ASR timestamps when
alignment fails. WhisperX does not decide physical cut boundaries; the
Waveform Boundary Engine does. Keep the adapter interface replaceable and do
not silently replace the verified CUDA/PyTorch stack.
If a separate WhisperX environment is already validated, configure
`alignment.python_path` and use the isolated local-only worker rather than
mixing torch installations in the parent application.

### 7. Editor handoff
Status: INCLUDED POST-MVP

Export timeline XML for target NLE workflows:
- Premiere
- DaVinci Resolve

Do not copy any proprietary project format implementation.
Use documented/open interchange structures and validate imports.

### 8. Batch processing
Status: INCLUDED POST-MVP

Batch analysis is useful for recurring sermon recordings.
Default:
- analyze only
- no automatic final render
- one heavy GPU job at a time

### 9. Chapter export
Status: INCLUDED POST-MVP

Generate editable YouTube chapter candidates from transcript and edited timestamp mapping.

### 10. VFR safety
Status: INCLUDED

Detect VFR and provide stable proxy/render handling.
Never modify source.

## Already present before this revision

- non-destructive timeline
- left/right padding concept
- cough/throat-clear detection
- VAD speech protection
- ASR word timestamps
- KEEP-range rendering
- NVENC output
- subtitle export
- project resume/cache

## Explicitly not prioritized

These may be useful in a general editor but are not core to sermon cleanup:
- punch zoom
- decorative transitions
- background music tools
- screen capture
- montage/stitch tools
- automatic multi-cam switching
- global turbo/fast-forward effects

The product should remain a specialized cleanup editor, not a general NLE.
