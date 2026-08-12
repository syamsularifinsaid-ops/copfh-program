# Local model setup

The application never downloads model binaries during `doctor`, `analyze`, or
the GUI. This keeps a church production machine reproducible and prevents a
library import from changing the environment unexpectedly.

## ASR and VAD

Install the explicit runtime extras and place the `faster-whisper` model in the
local Hugging Face cache. The default configuration is Korean `large-v3`, CUDA,
and `float16`; `local_files_only: true` makes a missing model fail clearly.
Automatic ASR model downloads are disabled by the application; install or
populate the local cache explicitly before analysis.

Silero VAD uses the packaged local `silero_vad.jit` resource from the installed
`silero-vad` wheel. Analysis checks that resource before loading the VAD model;
an incomplete installation fails explicitly instead of attempting a download.

For recordings longer than one configured chunk, the application writes bounded
temporary PCM16 WAV chunks (60 seconds by default) and runs one local
`faster-whisper` worker per chunk. Workers use the same local model cache and
return timestamped JSON to the parent process; they do not download models or
silently fall back to CPU. Increase `asr.chunk_seconds` only after validating
GPU memory and long-run stability on the target machine.

```powershell
python -m pip install -e ".[ml,ui,dev]"
python -m sermon_editor.cli model-status
```

## Cough/throat-clear SED

The PANNs adapter requires these two user-provided local assets:

```text
%USERPROFILE%\panns_data\Cnn14_DecisionLevelMax_mAP=0.385.pth
%USERPROFILE%\panns_data\class_labels_indices.csv
```

Use a trusted, checksum-verified copy of the PANNs AudioSet checkpoint and
label CSV. Do not invoke the old `panns-inference` automatic downloader. Check
readiness without downloading anything; the check also verifies that the CSV
contains the `Cough` and `Throat clearing` classes:

```powershell
python -m sermon_editor.cli model-status
```

The tested official sources are:

- checkpoint: [Zenodo record 3576403](https://zenodo.org/records/3576403), file
  `Cnn14_DecisionLevelMax_mAP=0.385.pth`, expected MD5
  `6e77a34d3faaf4b3d06b91e545ca5b69`;
- labels: [AudioSet `class_labels_indices.csv`](https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv)
  from the Google AudioSet CSV endpoint. The application records the checkpoint/label SHA-256 values in
  the SED cache fingerprint and records the installed `panns-inference`
  version in each returned frame score.

Download these files manually or through an audited provisioning step, verify
the checkpoint hash before copying it into `%USERPROFILE%\panns_data`, and do
not enable a library downloader on the production machine.

Keep the label CSV at the default `%USERPROFILE%\panns_data\class_labels_indices.csv`
even when passing `--sed-labels` or `sed.labels_path`. The tested
`panns-inference` runtime imports that conventional path before constructing
its detector; the application
therefore rejects a different runtime label path instead of allowing the library
to download or silently use a mismatched label index order. A custom checkpoint
path is supported when the required default label CSV is present.

If those assets are not present, choose the explicit no-SED path. It still runs
VAD, Korean ASR, protected-speech construction, transcript exports, and the
review/render pipeline; it does not claim to detect coughs. When
`model-status` reports `sed.ready=true`, the normal `Analyze` path enables the
local PANNs detector.

```powershell
python -m sermon_editor.cli analyze "C:\path\to\video.mp4.sermonedit" --skip-sed
```

## Default WhisperX alignment

WhisperX is the default word-alignment stage after the faster-whisper `large-v3`
transcript. The default policy is:

```yaml
alignment:
  enabled: true
  backend: whisperx
  required: false
  fallback_to_asr_timestamps: true
```

The same pipeline can be invoked explicitly with:

```powershell
python -m sermon_editor.cli analyze "C:\path\to\video.mp4.sermonedit" --skip-sed
```

WhisperX alignment is local-cache-only in this application. A WhisperX version
without the `model_cache_only` API, a missing local alignment model, or missing
local NLTK sentence data produces an explicit fallback; it never downloads
alignment weights or NLTK data during analysis. The project stores the original
faster-whisper timestamps separately, along with alignment status, confidence,
model/version, and the fallback error when applicable.

If WhisperX is unavailable or its model load fails, the default non-required
policy records the failure and keeps the ASR timestamps. CLI output and the GUI
status bar show `WhisperX fallback -> faster-whisper`; setting `required: true`
or `fallback_to_asr_timestamps: false` turns that condition into a hard gate.
WhisperX never decides physical cut boundaries: VAD plus word intervals protects
speech, then the Waveform Boundary Engine refines the final candidate boundary.

### Separate WhisperX environment

If WhisperX is already installed in a validated Python environment separate from
the app's faster-whisper/VAD/PANNs environment, set the path in the project
configuration:

```yaml
alignment:
  python_path: C:/path/to/.venv-whisperx/Scripts/python.exe
```

The app runs `whisperx_worker.py` in that interpreter with offline model flags
and `model_cache_only: true`. The worker returns aligned segments through a
UTF-8 JSON boundary and exits before the next GPU-heavy stage. A missing or
failed worker remains a visible non-fatal fallback under the default policy.

Check that separate runtime without downloading anything:

```powershell
python -m sermon_editor.cli model-status --alignment-python "C:\path\to\.venv-whisperx\Scripts\python.exe"
```
