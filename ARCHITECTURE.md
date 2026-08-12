# Architecture — v2

## 1. Pipeline

```text
Input Video
   |
[ffprobe + VFR detector]
   |
   +--> metadata
   +--> optional CFR preview proxy
   |
[analysis audio]
   |
[waveform feature cache]-----------------------------+
   |                                                 |
   +------------------+------------------+-----------+
                      |                  |
                 [Silero VAD]      [faster-whisper large-v3]
                      |                  |
                      |          [WhisperX forced alignment]
                      |          (fallback: ASR timestamps)
                      |                  |
                      +--------+---------+
                               |
                       [protected speech]
                               |
                  +------------+-------------+
                  |                          |
           [AudioSet/PANNs SED]     [Transcript Intelligence]
                  |                   filler/repeat/retake
                  +------------+-------------+
                               |
                     [candidate events]
                               |
                   [Waveform Boundary Engine]
                               |
                       [Decision Engine]
                               |
                         timeline.json
                               |
             +-----------------+-----------------+
             |                                   |
       [Fast Review UI]                    [Export Data]
             |
       approved removals
             |
       [KEEP range builder]
             |
      [timestamp mapping]
             |
      [FFmpeg/NVENC render]
             |
       [output validation]
```

## 2. Signal responsibilities

### SED
"What sounds like cough/throat clearing?"

### Transcript intelligence
"Which words/phrases look like filler, repeat, or retake?"

### VAD
"Where is speech likely active?"

### ASR and alignment
faster-whisper answers "What was said?" and provides the preserved original
word timing stream. WhisperX then answers "Where do those words align precisely?"
Its aligned timings are primary when available; the ASR stream remains separate.
If `alignment.python_path` is configured, WhisperX runs in the isolated
`whisperx_worker.py` subprocess so its PyTorch stack cannot replace the parent
ASR/VAD/SED environment.

### Waveform
"Where is the safest physical cut boundary?"

No single signal controls irreversible edits.

## 3. Waveform Boundary Engine

### Inputs
- raw candidate
- PCM samples
- RMS/energy cache
- optional zero-crossing/spectral features
- protected speech
- padding config

### Resolution
Default hop: 10 ms.
Implementation may use 5 ms for refinement without changing persisted public precision.

### Algorithm
For candidate `[a,b]`:
1. create search neighborhoods around `a` and `b`,
2. locate low-energy stable boundary candidates,
3. reject candidates intersecting protected speech,
4. score by:
   - lower local energy
   - distance from raw event edge
   - available quiet margin
   - continuity
5. choose best safe left/right pair,
6. apply configurable padding if still safe,
7. persist raw and refined bounds.

If refinement fails:
- never widen into speech,
- mark REVIEW.

### Boundary score example
Implementation-specific, but expose components rather than a magic opaque number.

## 4. Protected speech

```text
protected_speech =
    VAD speech
    UNION
    expanded WhisperX-aligned word intervals
    OR expanded faster-whisper word intervals when alignment falls back
```

Word interval expansion:
`[word.start - guard, word.end + guard]`

This union is intentionally conservative.

WhisperX is never a boundary authority. Candidate boundaries are always passed
to the Waveform Boundary Engine, which selects the final physical cut location
after this protected-speech check.

## 5. Cough candidate generation

SED output:
- class
- raw start/end
- peak/mean score
- model/version

Join neighboring frames into events.
Do not merge across protected speech.

## 6. Silence candidate generation

Use:
- waveform low-energy regions
- VAD non-speech

Transcript gap alone is insufficient.

Candidate:
- long enough non-speech interval
- preserve natural pause
- REVIEW-only initially

## 7. Transcript intelligence

### Filler
Configurable Korean patterns.
Candidate timestamps come from word/alignment timestamps.
Waveform then refines.

### Repeat
Detect adjacent repeated word/short phrase windows.

### False start / retake
Use local transcript similarity and timing:
- short aborted fragment
- short gap
- semantically/lexically similar restart
- later phrase is more complete

All transcript-intelligence edits are REVIEW-only initially.

## 8. Decision matrix

| Candidate | Confidence | Protected speech overlap | Boundary safe | Decision |
|---|---:|---:|---:|---|
| cough/throat clear | high | 0 | yes | AUTO_CUT |
| cough/throat clear | medium | 0 | yes | REVIEW |
| any | any | >0 | any | REVIEW |
| any | any | 0 | no | REVIEW |
| filler/retake/silence | any | any | any | REVIEW initially |
| low confidence | low | any | any | KEEP |

Rules may demote automation, never promote unsafe edits.

## 9. Fast Review

Build a non-destructive play queue from source ranges.

Modes:
- ALL
- CUT_CANDIDATES_ONLY
- REVIEW_ONLY
- KEPT_ONLY optional

Candidate-only item:
```json
{
  "event_id": "...",
  "play_start": 121.2,
  "event_start": 123.2,
  "event_end": 123.8,
  "play_end": 125.8
}
```

Controls:
- 1 / 1.5 / 2 / 3 / 4x
- next/previous candidate
- approve/reject
- loop current candidate
- context duration adjustment

Review playback is not the final render engine.

## 10. VFR architecture

Keep all project edit coordinates in seconds on the source timeline.

Probe:
- compare frame-rate metadata
- inspect timestamps where needed

Preview:
- if seeking is unstable, generate CFR preview proxy
- keep mapping 1:1 in elapsed time

Render:
- use timestamp-aware trims
- reset PTS
- output CFR by default when VFR is detected
- derive target fps from source average/nominal rate
- validate first/last timestamps, duration, and audio sync

## 11. Timestamp mapping

Maintain source KEEP ranges to edited ranges.

Use mapping for:
- SRT retiming
- chapter retiming
- preview navigation
- export XML timeline

Never repeatedly subtract cut durations in-place from original events.

## 12. XML export

Use adapter interface.

First implementation:
- a well-documented XML timeline format importable by Premiere/Resolve
- source media reference
- sequence/timeline frame rate
- clip instances for KEEP ranges
- audio/video linkage

Tests:
- golden XML fixture
- escaping/path tests
- fractional/non-integer fps tests
- VFR normalized-output case

Do not claim compatibility unless imported successfully in at least one target editor version.

## 13. Chapter generation

Input:
- edited transcript
- timestamp mapping

Generate candidate topical chapter boundaries.
Rules:
- enforce minimum separation
- avoid placing chapter inside removed range
- snap to nearby sentence start
- allow user edit
- export YouTube-style timestamp text

Chapter naming may use local heuristic/model or optional external model later; core app must work without cloud.

## 14. Batch

Queue object tracks:
- pending
- probing
- analyzing
- review_ready
- failed
- canceled
- rendered

Default:
- one GPU-heavy analysis at a time
- cache per project
- no auto-render

## 15. Model lifecycle on 16GB VRAM

Recommended:
1. waveform/VAD on CPU
2. ASR on GPU
3. WhisperX forced alignment
4. release unused ASR/alignment objects
5. SED on GPU
6. decision engine CPU

Measure before enabling concurrent GPU models.

## 16. Failure recovery

Each stage writes atomically and stores config/model hashes.
Changed stage inputs invalidate downstream outputs only.
