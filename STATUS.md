# STATUS

## 구현 버전

Sermon Auto Editor v0.2.0 — Phase 0–17 implementation baseline

## 현재 상태

핵심 로컬 편집 흐름은 구현되었습니다.

```text
원본 영상
  -> ffprobe / CFR·VFR
  -> .sermonedit 프로젝트 / SHA-256
  -> 분석 WAV / 10 ms waveform
  -> Silero VAD + faster-whisper large-v3 Korean ASR
  -> default WhisperX forced alignment (ASR timestamp fallback)
  -> PANNs/AudioSet SED or explicit no-SED mode
  -> protected speech union
  -> waveform boundary refinement
  -> AUTO_CUT / REVIEW / KEEP timeline
  -> GUI review / approval
  -> KEEP-range NVENC render
  -> A/V·duration·source checksum validation
      -> source/edited SRT, XML, chapters
```

## Latest verification update — 2026-08-09

- OBS Bible card export: added a fixed-size, transparent browser-source bundle
  with independent `main.html` and `reference.html` cards. Each card accepts
  exactly one verse, resolves Korean display text from the configured Majesty
  corpus (or accepts two manually verified texts), keeps the card canvas at a
  stable default `480 x 720`, and writes a local preview, metadata JSON, and
  OBS setup instructions under `exports\\obs_bible_overlay`. The CLI command is
  `obs-overlay`; the GUI exposes `OBS 성경 카드`. Focused OBS overlay tests plus
  UI smoke passed; full regression = **160 passed**.
- Bible-aware SRT export: added read-only SQLite loaders for the configured Majesty Korean corpus and KJV parallel corpus. SRT export now recognises explicit Korean book/chapter/verse references, common ASR book-name variants, and bounded follow-on `N절` references using transcript-to-verse similarity. Majesty is the displayed text; KJV validates matching verse keys. Raw ASR subtitles remain in `source.asr.srt`/`edited.asr.srt`, corrected subtitles are written to `source.srt`/`edited.srt`, and `exports/bible_citations.json` records the applied references. The real 2026-08-05 project used the supplied corpora successfully and produced **21** corrected citations; both corpora contain matching 31,102-verse keys. Focused Bible/config/SRT tests = 20 passed; full regression = **156 passed**.
- Korean UI localization: the attached review-window labels are now Korean while persisted enum/reason-code identifiers remain unchanged. Localized window title, project/video/analyze/render/export/batch/diagnostics controls, review modes and controls, table headers, event types, decisions, user states, reason codes, status messages, dialogs, CFR preview messages, and chapter editor labels. Windows `Malgun Gothic` is loaded for reliable Korean glyphs, and common raw Python alignment errors are translated in the UI while remaining verbatim in logs. Visual review of the real project window passed; UI smoke plus review tests = 8 passed; the latest full regression including Bible export tests = **156 passed**
- XML/calibration hardening: FCP XML now converts NTSC rates using the actual 1000/1001 frame scale, keeps audio/video clip frame ranges contiguous, refuses sub-frame KEEP clips and empty timelines, and the calibration loader/CLI rejects invalid tolerances, missing/corrupt project timelines, and missing manifest project directories. Chapter spacing CLI input is also no longer silently clamped. Focused XML/calibration tests = 25 passed; latest full regression = **156 passed**.
- Real-project XML QA: a separate export from the approved user project produced 16 KEEP clips and 108,693 sequence frames; parsed XML confirmed matching audio/video frame ranges and sequence duration equal to the sum of clip durations. The output was written to a temporary QA path, not the source project export.
- External-gate recheck: no Premiere Pro or DaVinci Resolve executable was found in the standard Windows install paths, and no user-domain labeled cough/speech-protection manifest is present in the project or supplied WhisperX environment. XML structural/fixture QA is green, but NLE import and representative Korean calibration remain unclaimed.
- Windows package/launch QA: `uv build --wheel` succeeded; the wheel installed into an isolated Python 3.12 environment with no network/dependency access, and the packaged `sermon-editor --help` plus packaged `calibrate` smoke exposed and executed the current CLI. The dependency-free wheel's diagnostic command returned the expected explicit `CPU_FALLBACK_EXPLICIT`/`BLOCKED` report because heavyweight ML packages are intentionally not bundled in the base wheel; the configured global runtime remains `GPU_READY`.
- User QA confirmation: on 2026-08-09 the user confirmed the cough/throat-clear candidates were correct and the edited video was watched and accepted. The human cut-review gate is complete for this artifact.
- WhisperX environment check: `C:\Users\pohan\Desktop\FreeBuff\sermon-auto-editor\.venv-whisperx` contains WhisperX 3.8.6, CUDA PyTorch, and the cached Korean alignment model. A local Korean WAV adapter smoke passed with WhisperX word timing; this verifies the alignment adapter/runtime, not the full app environment because that separate venv lacks the app's VAD/SED packages.
- Isolated alignment bridge: `alignment.python_path` and the packaged `whisperx_worker.py` now run WhisperX in the supplied separate environment without importing its torch stack into the main process. A read-only run against the existing 60-minute project's cached transcript/audio completed with `status=PARTIAL`, `backend=whisperx`, `model_version=whisperx=3.8.6;align-model=kresnik/wav2vec2-large-xlsr-korean`, 3,400 primary/ASR words, confidence `0.5143866415804328`, and no error. Unconfigured projects still use the explicit non-fatal faster-whisper fallback.
- Isolated pipeline E2E: a generated 3-second video ran through the real `AnalysisPipeline` with the supplied WhisperX venv and injected local ASR/VAD/SED fixtures. `analysis/alignment.json` recorded `status=PASS`, `fallback_used=false`, `word_timestamp_source=whisperx`, protected sources `vad,whisperx_aligned_word_intervals`, and `boundary_authority=waveform_boundary_engine`; the timeline was written successfully and the generated source checksum/size stayed unchanged.
- Diagnostics follow-up: `model-status` now reports the default Korean WhisperX model cache root and whether a complete local snapshot (`config.json` plus materialized weights, not a tiny Git-LFS pointer) is present; `ready` remains false until both the WhisperX package and local snapshot are available. No download or system-Python change was performed. Focused diagnostics/alignment/pipeline regression: 37 passed
- Latest regression after diagnostics change: `pytest -q` = **151 passed**; `compileall`, trailing-whitespace scan, `doctor --config config.example.yaml --json` (`PASS` / `GPU_READY`), and `uv build --wheel` all passed. `model-status --alignment-python <provided venv python.exe>` reports `alignment.ready: true` with WhisperX 3.8.6; the main process still reports its local package separately.
- Alignment readiness follow-up: official WhisperX `load_align_model` supports the configured `model_cache_only` path; local `punkt_tab` data is present. The default current-process `model-status` remains `ready: false` solely because WhisperX is not installed there; configured `alignment.python_path`, CLI `--alignment-python`, and GUI `--alignment-python` are the supported isolated-runtime paths. Full regression remains **151 passed**
- Codebase graph audit: the existing structural graph remains 1,033 nodes / 2,528 edges with no reported dangling endpoints. The attempted incremental semantic refresh could not run because the optional graphify OpenAI backend package is absent; this did not affect application tests or runtime validation.
- Current artifact recheck: the real project still contains 16 approved candidate events; `validate --require-cfr` reports `valid: true`, 3,623.168-second output, 0.001333-second A/V delta, both streams, and `source_unchanged: true`; source SHA-256 remains `3DCD53BDF0AD50D4539150A4C3432019E9B8C0222CA48B3CF16F4A67F92ECA36`
- Changed files: alignment configuration/adapter/pipeline/transcript persistence, isolated `whisperx_worker.py` and `alignment.python_path`, CLI model-status/analyze overrides, GUI status reporting, the Windows UTF-8 ASR worker boundary, the non-sticky WhisperX fallback cache rule, `pyproject.toml`, `config.example.yaml`, `DECISION_POLICY.md`, the six requested design documents plus `TIMEBOLT_INTEGRATION.md`, tests, and this status file
- Safety changes: promote WhisperX to the default word-alignment stage, preserve original faster-whisper timestamps, persist alignment status/confidence/model/version/fallback state, build protected speech from VAD plus aligned/fallback word intervals, and keep Waveform Boundary Engine as the final boundary authority
- Commands: `pytest -q`, `python -m compileall -q src tests`, trailing-whitespace scan, `git diff --check`, `python -m sermon_editor.cli doctor --json`, `python -m sermon_editor.cli model-status`, `uv build --wheel`, clean-venv wheel installation, and graphify update/cluster/diagnose
- Earlier results: 139 tests passed after the user-media worker and fallback-cache patches; GPU/NVENC and ASR/VAD/PANNs readiness passed; wheel entry point and full CLI help passed
- Follow-up audit: added `DECISION_POLICY.md` and replaced the obsolete Phase-0-only `CODEX_MASTER_PROMPT.md` wording with the current autonomous Phase workflow and default-WhisperX/fallback policy
- Earlier follow-up verification: `python -m pytest -q` = 139 passed; `python -m compileall -q src tests` = PASS; trailing-whitespace scan and `git diff --check` = PASS; `doctor --config config.example.yaml --json` = PASS / `GPU_READY`
- Continuation fix: a prior WhisperX fallback is now retried on a later analysis run so newly provisioned WhisperX/model assets are detected; existing VAD/ASR/SED caches remain reusable. Fallback audit lines are also persisted in `logs/alignment.log`. Focused alignment/pipeline tests = 30 passed; full regression = 139 passed
- Post-fix user-project check: cached re-analysis completed in 45.217 seconds with 16 `APPROVED` and 16 effective removals preserved; `WhisperX UNAVAILABLE` remained explicit, `logs/alignment.log` recorded the fallback, and the existing final MP4 revalidated successfully with 0.001333-second A/V delta and unchanged source SHA-256
- Latest CLI render timing check: `render --json` completed in 180.919 seconds (realtime factor 20.026x), returned `valid: true`, `source_unchanged: true`, and the independent CFR/A/V validation again passed with 0.001333-second delta
- Final packaging check after timing/logging changes: `uv build --wheel` succeeded and a clean Python 3.12 environment installed `dist/sermon_auto_editor-0.2.0-py3-none-any.whl`; the packaged `sermon-editor --help` exposed the complete CLI
- Graph evidence: after the diagnostics helper and UI localization, Graphify reports 1,033 nodes and 2,528 edges, missing/dangling endpoints 0, no same-endpoint collapse, and one standard-library import self-loop as an extractor naming artifact
- User-media E2E: the calibrated config re-ran on the 872.766341-second VFR sermon, then rendered a valid 872.733980-second CFR MP4 with both streams, 0.008980-second A/V delta, and unchanged source checksum
- User-media E2E: `C:\Users\pohan\Videos\2026-08-05 19-56-01.mp4` was opened into a separate `.sermonedit` project without modifying the 3,719,555,771-byte source; `init` took 7.664 seconds and recorded 3,647.5 seconds of CFR media
- User-media E2E: the first 948.386-second analysis attempt exposed a Windows cp949 encoding failure in the isolated ASR worker at chunk 49; the worker now forces UTF-8/backslash-safe diagnostics, and the clean retry completed in 983.976 seconds (16.400 minutes), exit 0
- User-media E2E: the completed run produced a 1,433,502-byte transcript, `WhisperX UNAVAILABLE` with `fallback_used=true` because the package is not installed, 16 PANNs review candidates, and 319 protected intervals; after explicit user approval, the 16 approved intervals were unioned to 15 physical removals and rendered to `exports/edited.mp4`
- User-media E2E render: the first approved `render` command took 194.565 seconds (FFmpeg render stage 182.162 seconds), produced a 1,023,755,550-byte 3,623.168-second H.264/AAC CFR MP4, and independent `validate --require-cfr` passed with 0.001333-second A/V delta and unchanged source checksum
- User-media exports: `source.srt`/`edited.srt` were generated and parsed (853 edited cues), `timeline.xml` parsed as well-formed FCP XML with 16 KEEP clips, and TXT/CSV/JSON chapters were generated (108 candidates); chapter wording remains a human-edit gate because it is transcript-derived
- A fresh 4-second CLI E2E with a local high-confidence SED JSON candidate was protected by the real Silero VAD interval and correctly classified `REVIEW`; explicit CLI approval then rendered a separate 3.513-second CFR MP4 with both streams, 0.013-second A/V delta, expected-duration validation, and unchanged synthetic source checksum
- Known remaining gates: user-domain labeled detection/speech-protection calibration and manual Premiere/DaVinci import. The separate WhisperX runtime smoke and the user's watch/listen QA are now recorded above.
- Next phase: obtain those external validation artifacts before claiming production accuracy or NLE compatibility

## 구현 위치

- 프로젝트·원본 검증: `project/store.py`, `project/timeline.py`
- 미디어·VFR·렌더·검증: `media/probe.py`, `media/vfr.py`, `media/ffmpeg.py`, `media/render.py`, `media/validate.py`
- 분석·보호·결정: `analysis/`, `decision/`, `review/`
- GUI·배치·내보내기: `ui/`, `batch/jobs.py`, `export/` (SRT 성경 본문 보정: `export/bible.py`)
- 회귀 검증: `tests/`의 156개 테스트, 합성 FFmpeg 미디어 E2E, 실제 CUDA VAD/ASR/PANNs/NVENC 스모크
- 실행·모델 안내: `START_SermonEditor.cmd`, `START_SermonEditor.ps1`, `README.md`, `MODEL_SETUP.md`

## Gate evidence — verified 2026-08-08

### Phase 0

- `python -m sermon_editor.cli doctor`: PASS / `GPU_READY`
- Windows 11, Python 3.12.10
- NVIDIA GeForce RTX 5060 Ti, compute capability 12.0, driver 595.79
- PyTorch 2.11.0+cu128, CUDA 12.8, FP16 smoke PASS
- CTranslate2 4.7.1, CUDA device count 1
- FFmpeg/ffprobe 8.1.1
- NVENC: H.264, HEVC, AV1

### Automated tests and static checks

- `python -m pytest -q`: **139 passed after the user-media worker and fallback-cache patches**
- `python -m compileall -q src tests`: PASS
- `git diff --check`: PASS for tracked diff content
- trailing-whitespace scan for source, launchers, and Markdown: PASS
- PySide6 offscreen MainWindow and real `.sermonedit`/media-load smoke: PASS (`LoadedMedia`)
- PySide6 offscreen review smoke: `REVIEW_ONLY` queue, 4x playback selection, approval persistence, and `CUT_CANDIDATES_ONLY` filtering: PASS (`2 passed` in `tests/test_ui_smoke.py`)
- GUI analysis, batch, and render paths run in background workers; Qt widget updates stay on the main thread
- Waveform boundary candidates now require bounded quiet frames, directional edge constraints, and persisted score/quiet-margin components; unsafe/no-transition cases demote to `REVIEW`
- VFR sampling ignores only the artificial gap between disjoint ffprobe sample windows; an isolated in-window irregular timestamp is classified `UNKNOWN`, while repeated irregularity and metadata disagreement remain `VFR`
- VFR probe tests distinguish a 2x sample-window tail artifact from an arbitrary irregular tail timestamp; the actual rendered file is now independently classified `CFR` by `probe_file`
- Render now writes to a private temporary output, validates it, and atomically replaces the requested generated file; cancel/failure preserves a previous valid export
- Analysis WAV extraction and VFR proxy generation use the same private temporary-output/atomic-replace boundary; candidate media is validated before replacement, and failed generation preserves the previous generated artifact
- VAD/ASR caches include stage-specific configuration fingerprints; timeline records alignment/SED/decision fingerprints
- Silero PCM ingestion avoids expanding long recordings into Python integer lists; transcript retake proposals distinguish short `false_start` candidates from broader `retake` candidates, both remaining REVIEW-only
- Unknown configured ASR/VAD/SED backends fail explicitly, and caller-supplied transcript event types cannot bypass the cough/throat-clear AUTO_CUT allowlist
- FCP XML declares UTF-8 for Unicode source/sequence names; KEEP ranges reject overlap or out-of-order input before mapping
- A golden FCP XML fixture locks KEEP-range frame mapping, source media linkage, and audio/video link serialization without claiming a specific NLE import compatibility
- Human approval/rejection is persisted as `USER_APPROVED`/`USER_REJECTED` reason codes, including after analysis re-run
- `Approve all safe` promotes only untouched `AUTO_CUT` events and preserves explicit user rejections
- Protected-speech-overlap candidates remain `REVIEW`/never `AUTO_CUT`, but retain a waveform boundary for an explicit, auditable human approval; VFR preview/render policy now follows stored or CLI-supplied media configuration
- Reopening an existing GUI project reuses its stored configuration before checking analysis audio/waveform caches
- Directly opening a CLI-created project in the GUI now prepares missing analysis audio and waveform caches before the first Analyze action
- WhisperX is now the default local-cache-only alignment stage: unsupported APIs, missing local models, missing NLTK sentence data, and non-finite alignment timestamps produce explicit faster-whisper fallback without downloads; alignment model/version/confidence/status and original ASR segments are persisted
- Review-session load reconciles stale `effective_remove` flags and filters malformed intervals before render/export can consume them
- Diagnostics enforce the configured RTX 5060 Ti / compute-capability target; model status reports ASR/VAD/WhisperX/PANNs readiness separately, while the default WhisperX alignment failure policy remains non-fatal because `required: false` and ASR timestamp fallback are enabled
- SRT word spacing and Introduction chapter source timestamps remain correct when adjacent tokens or the beginning of the source timeline are edited
- Configuration loading rejects source-protection disablement, implicit ASR downloads, non-zero AUTO_CUT speech-overlap allowance, invalid thresholds, and unsupported review modes
- Configuration booleans no longer use Python truthiness for strings such as `"false"`; source preservation and local-only ASR settings are rejected safely, and word timestamps remain mandatory for speech protection
- CFR validation samples frame timestamps even when rate metadata is incomplete; VFR rendering refuses to proceed without a positive target FPS, and `UNKNOWN` frame-rate classification is never silently treated as CFR
- Final render validation failure restores the previous generated output; source/generated hardlinks are rejected by media, render, and XML boundaries
- XML export refuses an output path equal to the source video, and edited chapter coordinates are bounded to source/edited durations
- Analysis-audio extraction validates mono PCM16/sample-rate/WAV integrity before atomic replacement; waveform stage records cache reuse or rebuild metadata with the source-audio hash
- Waveform caches validate source identity, PCM metadata, finite feature values, frame dimensions, and duration before reuse; malformed caches are rebuilt or rejected explicitly
- VAD caches reject malformed/non-finite speech intervals before reuse, preserving the speech-protection gate on cache corruption
- Local Whisper `large-v3` readiness requires a complete tokenizer/config/weights snapshot, preventing a missing-tokenizer fallback from attempting a network download
- Silero VAD now requires the packaged local `silero_vad.jit` resource before model loading and releases the CPU model after each stage; missing-resource regression coverage prevents an implicit download path
- PANNs runtime constructor/inference diagnostics are redirected to stderr so `analyze --json` keeps stdout machine-readable
- Phase 17 calibration now reports false `AUTO_CUT` count, damaged-speech event/seconds, and mean analysis/render realtime factors from manifest fields or persisted project stages
- `doctor --config config.example.yaml` verifies the configured RTX 5060 Ti/compute-capability target and CUDA FP16 smoke as `GPU_READY`
- Render output exposes the spec's optional `h264_nvenc` (default), `hevc_nvenc`, and `av1_nvenc` choices through stored `media.video_codec` or an explicit CLI override; the selected codec remains NVENC-only unless software fallback is explicitly requested
- PANNs setup documentation records the tested `panns-inference` conventional label-path constraint; a non-default label path is rejected before import so the library cannot trigger its downloader or use an unverified class-index mapping
- The official PANNs checkpoint was staged from Zenodo and accepted only after MD5 `6e77a34d3faaf4b3d06b91e545ca5b69`; the AudioSet CSV validated 527 rows with `Cough=47` and `Throat clearing=48`. SED fingerprints now include checkpoint/label hashes and the installed `panns-inference` version
- Long recordings use bounded PCM16 ASR chunks (`asr.chunk_seconds`, default 60 s). Each multi-chunk job runs in a one-shot local `faster-whisper` worker and returns only timestamped JSON; the worker exits before native CTranslate2 teardown can abort the parent process. Windows CLI output is explicitly UTF-8 so Korean/Unicode export reports do not fail on the active code page, including replacement characters emitted by ASR
- Automatic boundary padding is now shrunk before protected speech when possible; the added decision test confirms a high-confidence cough remains `AUTO_CUT` only with zero refined speech overlap

### Real media E2E

Using generated FFmpeg fixtures (4-second CFR and 10-second VFR):

- `init` created a non-destructive project and recorded the source SHA-256
- `analyze --skip-sed` completed real Silero VAD and CUDA `faster-whisper` ASR
- second analysis reused VAD/ASR/SED caches without rerunning the model stages
- `render` produced H.264 NVENC/AAC MP4
- `validate` reported valid output, 0.000 s A/V delta, expected duration, and unchanged source hash
- VFR `proxy` produced an audio-preserving CFR preview and `validate --require-cfr` passed
- VFR `analyze --skip-sed` and NVENC `render` produced a CFR H.264/AAC file; the latest CFR validation measured 0.004645 s A/V delta and the source checksum stayed unchanged
- Default `analyze` selects WhisperX, records an explicit `UNAVAILABLE` fallback when WhisperX is absent, and `--alignment none` remains an explicit identity/ASR path without re-running cached VAD/ASR
- A fresh 4-second CUDA smoke project loaded faster-whisper `large-v3` with `device=cuda`, `compute_type=float16`, and Silero VAD without relying on an existing transcript cache
- A fresh 3-second CFR project under a Korean Unicode filename completed `init` -> CUDA VAD/ASR (`--skip-sed`) -> NVENC render -> `validate`; output was valid with 0.000 s A/V delta and unchanged source checksum
- analysis caches recorded the analysis-WAV SHA-256 and a second run reused VAD/ASR/SED caches
- changing an explicit local SED score JSON invalidated only the SED cache and produced the new candidate
- PANNs default local assets are recognized at `%USERPROFILE%\panns_data`; checkpoint and label content hashes participate in SED cache invalidation
- `model-status` validates the local Silero packaged model resource and AudioSet CSV structure/required `Cough`/`Throat clearing` classes before reporting readiness; no PANNs import or model download is performed for this check
- a 4-second silent fixture with an explicit high-confidence SED candidate produced one `AUTO_CUT`; NVENC render shortened it to 3.613 s, retained video/audio, reported 0.013 s A/V delta, and kept the source checksum unchanged
- `validate --require-cfr` rejects the original VFR fixture and accepts the CFR proxy/render after sampled timestamp inspection
- post-patch VFR proxy generation passed candidate validation before atomic replacement (`valid: true`, A/V delta 0.040 s)
- VFR proxy and NVENC render were re-run after the safety changes; CFR validation passed with render A/V delta 0.004645 s
- CLI `render --video-codec hevc_nvenc` and `--video-codec av1_nvenc` each completed a validated 3-second GPU render; ffprobe reported `hevc` and `av1`, respectively
- wheel build (`uv build --wheel`) and clean-venv installed `sermon-editor --help` passed
- `export-srt`, `export-xml`, `chapters`, `review`, and sequential resumable `batch` command paths were re-run on the Unicode project; all completed successfully and the final render remained valid with an unchanged source checksum
- A user-owned 872.766341-second VFR video completed `init` -> analysis-audio/waveform -> Silero VAD -> 15 isolated CUDA `faster-whisper large-v3` workers (`analyze --skip-sed`); the first long-run native-abort finding was fixed by moving worker exit inside the live decode frame, then the rerun produced a 307,918-byte transcript, 121 protected intervals, 0 SED events, and 0 automatic cuts
- The 3,647.5-second user video `2026-08-05 19-56-01.mp4` completed the full default VAD + faster-whisper + PANNs path in 983.976 seconds after the ASR worker encoding fix; explicit user approval then produced a separate 3,623.168-second H.264/AAC NVENC render with 15 unioned removal ranges, 0.001333-second A/V delta, and source SHA-256 `3DCD53BDF0AD50D4539150A4C3432019E9B8C0222CA48B3CF16F4A67F92ECA36` unchanged
- The same real project produced a valid CFR preview (`proxy`, A/V delta 0.057565 s), a valid 872.733980-second H.264 NVENC/AAC render, and `validate --require-cfr` passed with video/audio streams, A/V delta 0.008980 s, and `source_unchanged: true`
- Earlier automated visual spot-checks at 10 s, 436 s, and 860 s showed valid decoded picture frames, graphics, and end subtitles; at that stage full watch/listen review remained a human gate, later cleared by the user's 2026-08-09 QA confirmation
- The real project exported source/edited SRT, FCP XML (`clips: 1`), and TXT/CSV/JSON chapters after the Windows UTF-8 console boundary fix; the later user watch/listen QA confirmed the candidate cuts and edited video
- A second full real-project analysis completed in 3.596 seconds with `vad_cached=True`, `transcript_cached=True`, and `sed_cached=True`, confirming restart/resume without re-running the GPU ASR worker
- With the verified local PANNs assets, the same 872.766341-second sermon completed the default SED path on CUDA: exactly 87,273 non-overlapping 10ms frames per target class, `panns-inference-0.1.1` runtime metadata, and no frame above the prior conservative `0.65` threshold. Re-running new projects with the calibrated `0.20` discovery threshold remains safe for this speech sample because its maximum cough/throat-clear scores were only `0.00924`/`0.01614`; this is a runtime smoke, not a positive cough recall claim
- A cache-resumed analysis using the current `config.example.yaml` (`candidate_threshold: 0.20`, `high_confidence_threshold: 0.85`) completed on that same user-owned source with `events: 0`, `auto_cuts: 0`, and 121 protected intervals; the stored project source configuration was left unchanged
- A second calibrated render was written to a separate generated output and validated with `valid: true`, 872.733980-second video/audio output, 0.008980-second A/V delta, both streams present, `source_unchanged: true`, and no validation errors; the source SHA-256 matched the project record (`4887d15a...f413d`)
- A checksum-verified public labeled cough WAV fixture (Zenodo dataset `data.zip`, MD5 `3a404bd76a0e58246360430734e98f9b`) produced real `cough`/`throat_clear` frame scores on CUDA; its peak cough score was `0.4180`, yielding review events at the calibrated `0.20` threshold while the `0.85` AUTO_CUT gate remained closed
- A batched CUDA smoke over that public set (296 files, 768 annotated cough intervals) found positive-only cough-event recall of `69.40%` at diagnostic/production discovery threshold `0.20`; it produced 226 predicted events, 22 outside annotated intervals, and no clean-speech/overlap/noise negatives were available for this dataset
- A separate fixed-commit ESC-50 CUDA file-level smoke (2,000 five-second files: 40 `coughing`, 1,960 non-cough classes) measured at threshold `0.20`: precision `97.06%`, recall `82.50%`, false-positive rate `0.051%`; at the previous `0.65` threshold it detected 0/40 positives. These are external file-level smoke metrics, not a Korean sermon production guarantee; the `0.85` high-confidence AUTO_CUT gate remains unchanged
- After the calibrated-threshold change, `uv build --wheel` rebuilt `dist/sermon_auto_editor-0.2.0-py3-none-any.whl`; a fresh no-dependency virtual environment installed it and exposed the complete `sermon-editor` CLI entry point

## Implemented phases

- Phase 1: source open, checksum, project resume, ffprobe metadata, VFR classification, CFR proxy plan, analysis audio
- Phase 2: PCM/waveform cache, 10 ms features, configurable low-energy detection, quiet-transition/quiet-margin boundary refinement, protected-interval gate, input-hash cache invalidation
- Phase 3: Silero VAD adapter and `faster-whisper large-v3` Korean word-timestamp adapter with version/input-aware cache
- Phase 4: default WhisperX forced-alignment adapter with preserved ASR timestamps, confidence/status/model/version persistence, isolated `python_path` worker support, non-fatal fallback, and waveform-only final boundary authority
- Phase 5: PANNs/AudioSet adapter, checksum-verified local assets, cough/throat-clear mapping, frame scores, aggregation, explicit local asset gate
- Phase 6: VAD union guarded ASR words, protected-speech-aware SED aggregation, reason-coded decision engine, no protected-speech `AUTO_CUT`
- Phase 7: PySide6 preview, waveform, event table with reason codes, candidate-only modes, 1–4x review, approval controls, keyboard shortcuts, context stop/loop, background analysis/batch work
- Phase 8: KEEP ranges, timestamp mapping, NVENC render, optional H.264/HEVC/AV1 NVENC selection, audio fades, audio-preserving CFR proxy, VFR-to-CFR render path, progress/cancel API, sampled timestamp/A/V validation, atomic generated-output replacement, render timing artifact
- Phase 9: source/edited SRT with source-to-edited timestamp mapping
- Phase 10–12: review-only silence, filler/custom phrase, repeat, false-start/retake candidates
- Phase 13: escaped FCP XML timeline export; compatibility deliberately unclaimed until manual NLE import
- Phase 14: sequential batch queue, persisted state, cooperative cancel/resume, sidecar-output exclusion, auto-render OFF
- Phase 15: transcript chapter candidates, removed-range-safe timestamp snapping, GUI timestamp/title editor, edited TXT/CSV/JSON export
- Phase 16: Windows `.cmd`/PowerShell launcher, model-status check, no bundled driver/CUDA installer
- Phase 17: labeled-manifest calibration metrics for precision, recall, boundary error, and false speech deletion overlap

## Explicit remaining validation

The following validation items remain outside the completed artifact gate:

1. PANNs cough/throat-clear precision/recall on representative Korean clean speech, cough-over-speech, throat-clear, mic bump, laughter/sneeze, and audience-noise samples. Public cough/non-cough smoke now exercises the calibrated discovery threshold, but a user-domain labeled manifest is still required; the real sermon smoke produced no candidate-level false positive.
2. Manual import of generated XML into a specific Premiere Pro and DaVinci Resolve version.

The current machine has no detected Adobe or Blackmagic installation under the
standard Program Files locations, so the XML import gate was not silently
substituted with a parser-only check.

The current machine now has the checksum-verified local PANNs checkpoint/label
pair, so the default `Analyze` path can run cough/throat-clear SED. Use
`Analyze (no SED)` or `--skip-sed` when a speech/transcript-only pass is desired.

The safety gate remains: automated `AUTO_CUT` must not intersect protected VAD/ASR speech. Human approval can deliberately override a candidate; that action is persisted in `timeline.json`.

## Run next

```powershell
python -m sermon_editor.cli model-status
python -m sermon_editor.cli gui
```

Run `Analyze` for the full local VAD + Korean ASR + PANNs path. Use `Analyze (no SED)` or `analyze --skip-sed` for the explicit speech/transcript-only path.

## Next gate

Run the full Phase 17 manifest on user-owned labeled cough/throat-clear and speech-protection samples. Verify the generated XML by importing it into the specific installed Premiere Pro and DaVinci Resolve versions before making compatibility claims.
