"""Generate fixed-size, transparent OBS browser sources for Bible verses.

The generated cards deliberately do not contain video or baked-in scene
coordinates. OBS can therefore move the main-text and reference-text cards
independently while their canvas dimensions remain stable.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path

from ..utils.paths import atomic_write_text
from .bible import BibleCitationEngine, BibleReference, parse_bible_references


DEFAULT_CARD_WIDTH = 480
DEFAULT_CARD_HEIGHT = 720


class OBSOverlayError(ValueError):
    """Raised when an OBS Bible card cannot be created safely."""


@dataclass(frozen=True)
class OverlayVerse:
    """One exact verse to display in an OBS card."""

    reference: str
    text: str
    source: str
    kjv_text: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "reference": self.reference,
            "text": self.text,
            "source": self.source,
            "kjv_text": self.kjv_text,
        }


@dataclass(frozen=True)
class OverlayBundle:
    """Paths and metadata for a generated OBS card bundle."""

    output_dir: str
    width: int
    height: int
    main_html: str
    reference_html: str
    preview_html: str
    metadata_json: str
    readme_txt: str

    def to_dict(self) -> dict[str, object]:
        return {
            "output_dir": self.output_dir,
            "width": self.width,
            "height": self.height,
            "main_html": self.main_html,
            "reference_html": self.reference_html,
            "preview_html": self.preview_html,
            "metadata_json": self.metadata_json,
            "readme_txt": self.readme_txt,
        }


def _clean_text(value: str, *, label: str) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise OBSOverlayError(f"{label} 본문이 비어 있습니다.")
    return text


def _parse_single_verse(value: str, *, label: str) -> BibleReference:
    references = parse_bible_references(str(value))
    if len(references) != 1:
        raise OBSOverlayError(
            f"{label}에는 성경 구절을 정확히 하나만 입력해야 합니다: {value}"
        )
    reference = references[0]
    if reference.verse_start != reference.verse_end:
        raise OBSOverlayError(
            f"{label}에는 한 절만 입력해야 합니다. 범위는 사용할 수 없습니다: {reference.label}"
        )
    return reference


def resolve_overlay_verse(
    reference: str,
    *,
    label: str,
    engine: BibleCitationEngine | None = None,
    text: str | None = None,
) -> OverlayVerse:
    """Resolve one reference, optionally using a manually supplied text.

    Manual text is useful when the operator already has a verified quotation.
    When omitted, the configured BibleCitationEngine supplies the Korean
    Majesty text and optionally retains KJV text for the audit metadata.
    """

    parsed = _parse_single_verse(reference, label=label)
    if text is not None and str(text).strip():
        return OverlayVerse(
            reference=parsed.label,
            text=_clean_text(text, label=label),
            source="사용자 입력",
        )
    if engine is None:
        raise OBSOverlayError(
            f"{label} 본문이 없으므로 마제스티 성경 경로가 필요합니다: {parsed.label}"
        )
    citation = engine.resolve(parsed)
    return OverlayVerse(
        reference=citation.reference,
        text=_clean_text(citation.text, label=label),
        source=citation.source,
        kjv_text=citation.kjv_text,
    )


def _card_html(*, title: str, verse: OverlayVerse, width: int, height: int) -> str:
    safe_title = escape(title, quote=True)
    safe_reference = escape(verse.reference, quote=True)
    safe_text = escape(verse.text, quote=False)
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width={width}, height={height}, initial-scale=1">
  <title>{safe_title} - {safe_reference}</title>
  <style>
    :root {{
      --card-width: {width}px;
      --card-height: {height}px;
      --gold: #e6c878;
      --paper: #fffdf7;
      --panel: rgba(12, 20, 34, 0.94);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
      width: var(--card-width);
      height: var(--card-height);
      margin: 0;
      overflow: hidden;
      background: transparent;
    }}
    body {{
      color: var(--paper);
      font-family: "Malgun Gothic", "Noto Sans KR", "Apple SD Gothic Neo", sans-serif;
    }}
    .card {{
      width: 100%;
      height: 100%;
      display: flex;
      flex-direction: column;
      padding: 48px 42px 44px;
      border: 2px solid rgba(230, 200, 120, 0.88);
      border-radius: 24px;
      background: var(--panel);
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.26);
    }}
    .title {{
      color: var(--gold);
      font-size: 26px;
      font-weight: 700;
      letter-spacing: 0.04em;
      line-height: 1.35;
    }}
    .reference {{
      margin-top: 12px;
      color: var(--paper);
      font-size: 31px;
      font-weight: 700;
      line-height: 1.35;
    }}
    .rule {{
      width: 72px;
      height: 3px;
      margin: 24px 0 26px;
      background: var(--gold);
      border-radius: 3px;
    }}
    .verse {{
      min-height: 0;
      flex: 1;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
    }}
    .verse-text {{
      width: 100%;
      color: var(--paper);
      font-size: 44px;
      font-weight: 600;
      line-height: 1.72;
      letter-spacing: -0.015em;
      text-align: left;
      white-space: pre-wrap;
      word-break: keep-all;
      overflow-wrap: anywhere;
    }}
    .source {{
      margin-top: 26px;
      color: rgba(255, 253, 247, 0.62);
      font-size: 17px;
      line-height: 1.4;
      text-align: right;
    }}
  </style>
</head>
<body>
  <main class="card" aria-label="{safe_title} {safe_reference}">
    <div class="title">{safe_title}</div>
    <div class="reference">{safe_reference}</div>
    <div class="rule" aria-hidden="true"></div>
    <section class="verse"><div class="verse-text" id="verse-text">{safe_text}</div></section>
    <div class="source">{escape(verse.source, quote=True)}</div>
  </main>
  <script>
    // Keep the card dimensions fixed for OBS while reducing only the font size
    // when an unusually long single verse needs more vertical room.
    function fitVerse() {{
      const box = document.querySelector('.verse');
      const text = document.querySelector('#verse-text');
      if (!box || !text) return;
      let size = 44;
      text.style.fontSize = size + 'px';
      while (text.scrollHeight > box.clientHeight && size > 20) {{
        size -= 1;
        text.style.fontSize = size + 'px';
      }}
    }}
    window.addEventListener('load', fitVerse);
    window.addEventListener('resize', fitVerse);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(fitVerse);
  </script>
</body>
</html>
"""


def _preview_html(*, width: int, height: int) -> str:
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>OBS 성경 카드 미리보기</title>
  <style>
    html, body {{ min-height: 100%; margin: 0; }}
    body {{
      display: flex;
      gap: 24px;
      align-items: flex-start;
      padding: 24px;
      background: #20252d;
      font-family: "Malgun Gothic", "Noto Sans KR", sans-serif;
    }}
    iframe {{
      width: {width}px;
      height: {height}px;
      border: 0;
      flex: 0 0 auto;
    }}
  </style>
</head>
<body>
  <iframe src="main.html" title="본문 말씀"></iframe>
  <iframe src="reference.html" title="참조 말씀"></iframe>
</body>
</html>
"""


def _readme(*, output_dir: Path, width: int, height: int) -> str:
    main_url = (output_dir / "main.html").resolve().as_uri()
    reference_url = (output_dir / "reference.html").resolve().as_uri()
    preview_url = (output_dir / "preview.html").resolve().as_uri()
    return f"""OBS 성경 카드

생성 크기: {width} x {height}px

1. OBS에서 '브라우저' 소스를 추가합니다.
2. 본문 소스 URL에 아래 주소를 넣습니다.
   {main_url}
3. 참조 소스 URL에 아래 주소를 넣습니다.
   {reference_url}
4. 브라우저 소스 크기는 각각 {width} x {height}px로 둡니다.
5. 두 소스를 OBS 캔버스에서 원하는 위치로 이동합니다.

두 카드는 영상에 위치를 굽지 않은 투명 배경 소스입니다.
구절 전체를 표시하기 위해 긴 구절에서 글자 크기만 자동으로 줄입니다.
장면 전체 미리보기: {preview_url}
"""


def write_obs_overlay_bundle(
    output_dir: str | Path,
    *,
    main: OverlayVerse,
    reference: OverlayVerse,
    width: int = DEFAULT_CARD_WIDTH,
    height: int = DEFAULT_CARD_HEIGHT,
) -> OverlayBundle:
    """Write two independent OBS browser cards and a local preview page."""

    try:
        width = int(width)
        height = int(height)
    except (TypeError, ValueError) as exc:
        raise OBSOverlayError("OBS 카드 크기는 정수여야 합니다.") from exc
    if width < 240 or height < 320:
        raise OBSOverlayError("OBS 카드 크기는 최소 240 x 320px 이상이어야 합니다.")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    main_path = output / "main.html"
    reference_path = output / "reference.html"
    preview_path = output / "preview.html"
    metadata_path = output / "overlay.json"
    readme_path = output / "README_OBS.txt"
    metadata = {
        "format_version": 1,
        "kind": "obs_bible_overlay",
        "width": width,
        "height": height,
        "cards": {
            "main": main.to_dict(),
            "reference": reference.to_dict(),
        },
        "files": {
            "main": str(main_path),
            "reference": str(reference_path),
            "preview": str(preview_path),
        },
    }
    atomic_write_text(main_path, _card_html(title="본문 말씀", verse=main, width=width, height=height))
    atomic_write_text(
        reference_path,
        _card_html(title="참조 말씀", verse=reference, width=width, height=height),
    )
    atomic_write_text(preview_path, _preview_html(width=width, height=height))
    atomic_write_text(metadata_path, json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    atomic_write_text(readme_path, _readme(output_dir=output, width=width, height=height))
    return OverlayBundle(
        output_dir=str(output),
        width=width,
        height=height,
        main_html=str(main_path),
        reference_html=str(reference_path),
        preview_html=str(preview_path),
        metadata_json=str(metadata_path),
        readme_txt=str(readme_path),
    )

