# Sermon Auto Editor

설교·강의 영상에서 기침·헛기침·긴 침묵·필러·반복·재시작을 편집 후보로 만들고, VAD/자막의 보호 구간과 파형 경계 보정을 거쳐 검토·렌더링하는 Windows 로컬 편집기입니다.

원본 영상은 항상 읽기 전용으로 취급합니다. 자동 판단은 후보를 만드는 데만 사용하고, `AUTO_CUT`은 기침/헛기침이면서 보호 발화와 겹치지 않고 파형 경계 보정이 성공한 경우에만 허용합니다. 긴 침묵·필러·반복·재시작은 기본적으로 `REVIEW`입니다.

## 설치와 점검

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[ml,ui,dev]"
.\.venv\Scripts\python.exe -m sermon_editor.cli doctor
.\.venv\Scripts\python.exe -m sermon_editor.cli model-status
.\.venv\Scripts\python.exe -m pytest
```

이미 CUDA/FFmpeg가 검증된 Python 환경을 사용 중이면 가상환경 생성·설치를 생략할 수 있습니다. 런처는 `.venv`가 있으면 그 환경을 우선 사용합니다.

아래 CLI 예시는 `.venv`를 활성화한 PowerShell에서 실행하거나, 각 명령의
`python`을 `\.venv\Scripts\python.exe`로 바꿔 실행하세요. 이 프로젝트는
`src` 레이아웃을 사용하므로 전역에 설치된 동명의 `sermon_editor` 패키지와
섞이지 않도록 [START_SermonEditor.cmd](<C:/Users/pohan/Documents/ChatGPT/영상 편집 프로그램/START_SermonEditor.cmd>)
런처를 사용하는 것이 가장 안전합니다.

`doctor`는 CUDA/NVENC를 확인하고 CPU로 조용히 전환하지 않습니다. `model-status`에서 ASR/VAD/WhisperX/PANNs 준비 상태를 각각 확인할 수 있으며, WhisperX는 기본 alignment지만 `required: false`라 미설치 시 faster-whisper timestamp fallback으로 계속 진행합니다. PANNs 자산이 없으면 SED만 명시적으로 준비되지 않은 것으로 표시됩니다. 자세한 모델 설치 방법은 [MODEL_SETUP.md](<C:/Users/pohan/Documents/ChatGPT/영상 편집 프로그램/MODEL_SETUP.md>)를 참고하세요.

결정·보호·승인·렌더 안전 규칙은 [DECISION_POLICY.md](<C:/Users/pohan/Documents/ChatGPT/영상 편집 프로그램/DECISION_POLICY.md>)에 정리되어 있습니다.

## GUI로 편집하기

```powershell
python -m sermon_editor.cli gui
# 별도 WhisperX 환경을 GUI에 일회성으로 지정:
# python -m sermon_editor.cli gui "$project" --alignment-python "C:\path\to\.venv-whisperx\Scripts\python.exe"
```

GUI에서 `Open video`로 원본을 열면 옆에 `.sermonedit` 프로젝트가 생성되고 분석 오디오·파형 캐시가 준비됩니다. 기존 `.sermonedit` 프로젝트를 직접 열어도 저장된 설정을 사용하고, 누락되거나 오래된 분석 오디오·파형 캐시를 첫 분석 전에 준비합니다. `Analyze`는 설치된 SED를 사용하고, SED 모델 파일이 아직 없으면 `Analyze (no SED)`를 명시적으로 선택할 수 있습니다. 분석·배치·렌더는 백그라운드에서 실행되며, 렌더 취소와 배치 취소/재개를 지원합니다. 분석이 끝나면 후보 검토, `A` 승인, `R` 거절, `U` 초기화, `N/P` 다음·이전, `Space` 재생, 1–4배속 검토와 `Render edited.mp4`가 가능합니다. 이벤트 표에는 결정 이유 코드도 표시됩니다. `Export SRT`, `Export XML`, `Export chapters`(제목·source/edited seconds 편집 대화상자 포함), `Diagnostics`, 배치 분석 버튼도 제공됩니다. VFR 원본은 `Create CFR proxy`로 음성이 포함된 CFR 검토 프록시를 만들 수 있습니다.

원본에서 바로 시작하는 런처도 제공합니다.

```powershell
.\START_SermonEditor.cmd
.\START_SermonEditor.cmd "C:\path\to\sermon.mp4.sermonedit"
```

프로젝트 폴더에 `.venv\Scripts\python.exe`가 있으면 두 런처가 그 환경을 우선 사용합니다. 글로벌 `sermon_editor` 패키지와 충돌하는 PC에서는 프로젝트 전용 가상환경을 사용하세요.

## CLI 전체 흐름

```powershell
$video = "C:\path\to\sermon.mp4"
$project = "$video.sermonedit"

python -m sermon_editor.cli init $video --json
python -m sermon_editor.cli analyze $project --json
# PANNs 자산이 없거나 SED를 의도적으로 끄는 명시적 음성/자막 분석:
# python -m sermon_editor.cli analyze $project --skip-sed --json
# 별도 WhisperX 환경을 사용할 때:
# python -m sermon_editor.cli analyze $project --alignment-python "C:\path\to\.venv-whisperx\Scripts\python.exe" --json
# PANNs 자산은 자동 다운로드하지 않으며, 기본 로컬 경로를 명시할 수도 있습니다:
# python -m sermon_editor.cli analyze $project --sed-checkpoint "$env:USERPROFILE\panns_data\Cnn14_DecisionLevelMax_mAP=0.385.pth" --sed-labels "$env:USERPROFILE\panns_data\class_labels_indices.csv" --json

python -m sermon_editor.cli review $project --mode REVIEW_ONLY
python -m sermon_editor.cli render $project --json
# 선택형 NVENC 출력: h264_nvenc(기본값), hevc_nvenc, av1_nvenc
# python -m sermon_editor.cli render $project --video-codec hevc_nvenc --json
# 저장된 media.vfr_render_to_cfr 정책을 쓰며, 필요하면 --config로 일회성 override:
# python -m sermon_editor.cli render $project --config config.example.yaml --json
python -m sermon_editor.cli export-srt $project --json
python -m sermon_editor.cli export-xml $project --json
python -m sermon_editor.cli chapters $project --json
python -m sermon_editor.cli validate "$project\exports\edited.mp4" --source $video --json
```

`exports/chapters.json`의 제목·시간을 직접 수정한 뒤 `chapters --input-json exports/chapters.json`으로 TXT/CSV/JSON을 다시 만들 수 있습니다.

기본 설정은 사용자가 지정한 `마제스티.bbl.mybible`와 `KJV.SQLite3`를
사용하도록 되어 있습니다. 프로젝트 설정의 `bible.majesty_path`와
`bible.kjv_path`를 다른 로컬 복사본으로 바꿀 수도 있습니다. SRT 내보내기 때
성경 인용을 보정하며, 책·장·절이 명시된 경우와 앞에서 읽은
책·장 뒤에 이어지는 `N절` 형식을 인식하며, 발음이 흔들린 책 이름도 일부
ASR 별칭으로 처리합니다. 표시되는 본문은 항상 마제스티이며 KJV는 구절 키
검증용으로만 읽습니다. 원래 ASR 자막은 `source.asr.srt`와
`edited.asr.srt`로 보존하고, 보정된 결과는 `source.srt`와 `edited.srt`로
생성합니다. 적용 내역은 `exports/bible_citations.json`에 기록됩니다.

일회성으로 경로를 지정할 수도 있습니다.

```powershell
python -m sermon_editor.cli export-srt $project `
  --bible-majesty "C:\path\to\마제스티.bbl.mybible" `
  --bible-kjv "C:\path\to\KJV.SQLite3" --json
```

성경 본문을 적용하지 않은 원시 SRT가 필요하면 `--no-bible`을 사용합니다.

## OBS 본문·참조 성경 카드

영상에 좌우 위치를 미리 굽지 않고, OBS에서 각각 이동할 수 있는 고정 크기
브라우저 소스를 만들 수 있습니다. 본문과 참조는 각각 정확히 한 절이어야
하며, 본문을 생략하면 프로젝트 설정의 마제스티 성경에서 조회합니다.

```powershell
python -m sermon_editor.cli obs-overlay "C:\path\to\sermon.mp4.sermonedit" `
  --main-reference "마태복음 4:23" `
  --reference-reference "신명기 8:3" `
  --json
```

생성물은 프로젝트의 `exports\obs_bible_overlay\`에 저장됩니다.
`main.html`과 `reference.html`을 각각 OBS 브라우저 소스로 추가하고, 두 소스의
크기를 기본 `480 x 720`으로 둔 뒤 원하는 위치로 이동하면 됩니다.
`preview.html`은 두 카드를 함께 확인하는 미리보기이고, `README_OBS.txt`에는
Windows 파일 URL이 기록됩니다. 검증된 본문을 직접 넣어야 하는 경우에는
`--main-text`와 `--reference-text`를 함께 지정할 수 있습니다.

실제 라벨 세트가 준비되면 [calibration.example.json](<C:/Users/pohan/Documents/ChatGPT/영상 편집 프로그램/calibration.example.json>) 형식으로 자동 컷과 정답 구간을 비교합니다. 각 case는 `reference_events`와 `protected_speech`를 반드시 명시해야 하며, `predicted_events` 또는 `project` 중 하나가 필요합니다. 상대 `project` 경로는 manifest 파일 기준으로 해석됩니다. 빈 manifest는 안전 게이트를 통과하지 못합니다.
calibration 결과에는 detection precision/recall, 평균 경계 오차, 보호 발화가 손상된 `AUTO_CUT` 개수·시간, 그리고 프로젝트에 기록된 분석/렌더 realtime factor가 포함됩니다.

```powershell
python -m sermon_editor.cli calibrate "C:\path\to\calibration.json" --json
```

`analyze`는 프로젝트에 분석 오디오와 파형 캐시가 없으면 자동으로 생성합니다. 기본 흐름은 faster-whisper `large-v3` transcript 생성 후 WhisperX forced alignment이며, YAML 기본값은 `alignment.enabled: true`, `backend: whisperx`, `required: false`, `fallback_to_asr_timestamps: true`입니다. WhisperX가 없거나 실패하면 원래 faster-whisper timestamp를 보존하고 해당 사실을 `analysis/alignment.json`, `logs/alignment.log`, CLI, GUI에 표시합니다. protected speech는 VAD와 선택된 word interval의 union이며, 실제 컷 경계는 항상 Waveform Boundary Engine이 정합니다. `--alignment none`은 명시적으로 ASR timestamp 경로를 선택합니다. VFR 원본은 `probe`에서 감지되고 필요하면 다음으로 CFR 미리보기를 만들 수 있습니다.

WhisperX가 별도 검증된 가상환경에 설치되어 있으면 프로젝트 설정의
`alignment.python_path`에 그 환경의 `python.exe`를 지정할 수 있습니다. 이
경우 `whisperx_worker.py`가 로컬 전용 subprocess로 실행되어 메인
faster-whisper/VAD/PANNs 환경과 PyTorch를 섞지 않습니다.

긴 영상은 `asr.chunk_seconds`(기본 60초) 단위의 임시 PCM16 청크로 나누어 처리합니다. 여러 청크가 필요한 경우 각 청크는 별도 local-only `faster-whisper` worker에서 처리되고, 부모 프로세스에는 타임스탬프가 보존된 JSON만 합쳐집니다. worker는 CUDA 모델의 native 종료 문제가 전체 GUI/프로젝트를 중단시키지 않도록 한 번만 실행되고 종료됩니다.

ffprobe가 CFR/VFR을 확정할 수 없는 경우에는 `UNKNOWN`으로 보존합니다. 이 상태를 CFR로 묵인하지 않으며, 양의 목표 FPS가 있는 명시적 CFR 정규화 경로에서만 렌더합니다.

파형 경계 엔진은 `waveform.boundary_quiet_energy_threshold`로 내부 경계의 조용한 프레임 기준을 조정하고, 긴 침묵 후보는 `silence.low_energy_threshold`와 최소 지속시간·양쪽 자연 pause 설정을 함께 사용합니다. 경계 보정은 검색 반경 안의 저에너지 전이와 quiet margin을 기록하며, 안전한 조용한 경계를 찾지 못하면 `REVIEW`로 강등됩니다.

보호 발화와 겹친 후보도 자동으로 삭제하지 않고 `REVIEW`로 남깁니다. 해당 후보에는 검수용 파형 경계를 보존하므로, 사람이 명시적으로 승인한 경우에만 최종 렌더에서 제거됩니다. `AUTO_CUT` 자체는 보호 발화와 겹칠 수 없습니다. 기본 SED 후보 발견 임계값은 `0.20`, 높은 신뢰도 임계값은 `0.85`이며, `0.20`~`0.85` 점수는 계속 `REVIEW`로만 처리됩니다.

`auto_cut_max_speech_overlap_seconds`는 안전상 `0.0`이어야 하며, transcript-intelligence 자동 컷 설정은 예약 필드일 뿐 현재 항상 `REVIEW`로 처리됩니다.

```powershell
python -m sermon_editor.cli proxy $project --json
```

분석 결과는 `analysis/probe.json`, `analysis/vad.json`, `analysis/transcript.json`, `analysis/alignment.json`, `analysis/sed_events.json`, `analysis/transcript_events.json`, `analysis/timeline.json`에 원자적으로 저장됩니다. VAD·ASR·SED 캐시에는 분석 WAV SHA-256과 백엔드·모델·설정 fingerprint가 기록되어 입력 오디오·모델 설정·명시적 SED 점수 파일이 바뀌면 해당 단계만 다시 실행합니다. 재실행 시 기존 승인·거절 상태와 `USER_APPROVED`/`USER_REJECTED` 사유도 보존됩니다.

## 배치

폴더의 GPU 무거운 분석은 한 번에 하나씩 수행하며 자동 렌더링하지 않습니다.

```powershell
python -m sermon_editor.cli batch "C:\path\to\sermons" --skip-sed --json
python -m sermon_editor.cli batch "C:\path\to\sermons" --resume --json
```

배치는 GPU 무거운 작업을 순차 실행하고 `.sermonedit-batch.json`에 상태를 저장합니다. 자동 렌더링은 하지 않으며, `--resume`으로 검토 준비 상태를 건너뛰어 재개합니다. 기존 `.sermonedit` sidecar 안의 cache/export 영상은 입력으로 다시 수집하지 않습니다.

## 현재 검증 경계

자동 테스트와 합성 FFmpeg 미디어에서 프로젝트 생성, CFR/VFR probe, 음성 포함 CFR 프록시, 분석 오디오, 파형, 실제 CUDA VAD/`faster-whisper` 캐시, 보호 발화 결정, NVENC 렌더, A/V 검증, SRT/XML/챕터/배치 흐름을 검증합니다. 현재 사용자 영상은 16개 기침/헛기침 후보와 최종 편집본의 사람 시청·청취 QA까지 완료되었고, 별도 WhisperX 환경의 전체 transcript 정렬도 확인되었습니다. 대표적인 한국어 라벨 데이터의 기침 검출 정밀도·재현율과 생성 XML의 Premiere/DaVinci 실제 import는 여전히 별도 게이트입니다. XML은 실제 import가 확인되기 전까지 호환성을 보장하지 않습니다.
