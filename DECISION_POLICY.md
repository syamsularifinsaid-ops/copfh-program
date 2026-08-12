# Decision Policy — Sermon Auto Editor v2

This document is the audit-facing policy for converting analysis candidates
into a reviewable, non-destructive timeline. It is intentionally conservative:
leaving a cough is preferable to deleting spoken content.

## Decision order

```text
source checksum
  -> VAD + guarded primary word intervals
  -> candidate discovery
  -> waveform boundary refinement
  -> protected-speech overlap gate
  -> AUTO_CUT / REVIEW / KEEP
  -> explicit user approval or rejection
  -> unioned removals -> KEEP ranges
  -> render -> independent media validation
```

The source video is never an output target. Every project stores the source
path, size, and SHA-256 before analysis and verifies that identity before
review, render, and export.

## Protected speech

The protected-speech interval set is the union of:

1. Silero VAD speech intervals.
2. Guarded word intervals from the primary alignment stream.
3. The original faster-whisper word intervals when WhisperX is unavailable or
   fails under the default non-fatal fallback policy.

The configured word guard is applied before the union. The selected word
source, alignment status, backend, model/version, confidence, error, and
fallback state are persisted in `analysis/alignment.json` and the timeline.

WhisperX supplies word timing only. It never selects a physical cut boundary.
The Waveform Boundary Engine selects and records the final boundary within its
bounded search neighborhood.

## Candidate classes

| Candidate type | Discovery | Automatic removal | Default |
|---|---|---|---|
| `cough` | PANNs/AudioSet score | Allowed only at high confidence, zero refined speech overlap, safe waveform boundary, and duration limit | `AUTO_CUT` eligible |
| `throat_clear` | PANNs/AudioSet score | Same gate as cough | `AUTO_CUT` eligible |
| `long_silence` | waveform low energy + no VAD speech | Never automatic until separately calibrated | `REVIEW` |
| `filler` | transcript words/configured tokens | Never automatic | `REVIEW` |
| `custom_phrase` | configured transcript phrase | Never automatic | `REVIEW` |
| `repeat` | adjacent repeated word/phrase | Never automatic | `REVIEW` |
| `false_start` | local transcript restart pattern | Never automatic | `REVIEW` |
| `retake` | local transcript similarity/restart pattern | Never automatic | `REVIEW` |

The discovery threshold is separate from the automatic-cut threshold. A
medium-confidence event may be useful in the review queue but can never become
`AUTO_CUT` merely because it has a usable waveform boundary.

## AUTO_CUT gate

An event may be classified `AUTO_CUT` only when all conditions hold:

- its type is `cough` or `throat_clear`;
- its confidence is at least the configured high-confidence threshold;
- the raw candidate has no protected-speech overlap;
- the refined interval has no protected-speech overlap;
- Waveform Boundary Engine refinement returns `PASS`;
- the refined duration is within `max_auto_cut_seconds`;
- the refined interval is finite and valid.

Any failed condition yields `REVIEW` or `KEEP`; it never silently lowers the
gate. In particular, speech-overlap candidates remain `REVIEW` even when the
waveform boundary is retained for an auditable human decision.

## Waveform boundaries

The boundary engine receives raw detector bounds and applies configured
pre/post padding, a bounded search radius, local energy/quiet-transition
checks, and protected-speech guards. It persists:

- raw bounds;
- proposed padded bounds;
- refined bounds;
- refinement status and confidence;
- edge energies and quiet margin;
- protected-overlap seconds;
- padding-shrink and reason-code details.

An AI or STT timestamp is never copied directly into a physical cut without
this refinement step.

## Human review and overrides

Each event has a separate `user_state`:

- `PENDING`: no human decision yet;
- `APPROVED`: remove the refined interval, including an explicit override of a
  `REVIEW` decision;
- `REJECTED`: keep the interval.

User actions add `USER_APPROVED` or `USER_REJECTED` reason codes and are
persisted in `analysis/timeline.json`. Reopening a project and reloading the
session must preserve those decisions. `approve-safe` approves only untouched
`AUTO_CUT` events; it does not approve review-only events.

Explicit approval is auditable but does not relabel a protected-speech event as
an automatic cut. It remains a user-authorized removal in the render plan.

## Removal union and rendering

Approved/effective refined intervals are unioned before building KEEP ranges so
overlapping candidates are removed once. KEEP ranges are mapped from source
time to edited time, then audio and video are trimmed together and concatenated
with short audio fades. The default output is H.264 NVENC/AAC MP4; software
fallback requires an explicit flag.

Render output is written through a private temporary file, validated, and then
atomically moved to the requested generated path. The validator checks:

- output exists and is readable;
- video and audio streams are present;
- expected duration and A/V delta;
- CFR when required;
- source SHA-256 is unchanged.

## Audit fields

Every timeline event records detector/model metadata, raw and refined times,
confidence, decision, user state, overlap metrics, refinement data, effective
removal state, and reason codes. Project stages record cache fingerprints,
source hashes, output paths, validation results, and render timing.

