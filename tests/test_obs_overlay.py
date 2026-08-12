from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from sermon_editor.export.obs_overlay import (
    OBSOverlayError,
    resolve_overlay_verse,
    write_obs_overlay_bundle,
)
from sermon_editor.export.bible import BibleCitationEngine
from sermon_editor.cli import main
from sermon_editor.project.store import ProjectStore


def _write_fixture_corpus(path, table: str, *, prefix: str) -> None:
    connection = sqlite3.connect(path)
    connection.execute(
        f"CREATE TABLE {table} "
        "(book_number INTEGER, chapter INTEGER, verse INTEGER, text TEXT)"
    )
    rows = []
    for book_number in range(1, 67):
        for chapter in range(1, 21):
            for verse in range(1, 31):
                value = f"{prefix} {book_number}:{chapter}:{verse}"
                if (book_number, chapter, verse) == (58, 11, 4):
                    value = f"{prefix} 히브리서 11장 4절 본문"
                rows.append((book_number, chapter, verse, value))
    connection.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?)", rows)
    connection.commit()
    connection.close()


def test_obs_overlay_resolves_exact_verses_and_writes_fixed_cards(tmp_path) -> None:
    majesty = tmp_path / "마제스티.bbl.mybible"
    kjv = tmp_path / "KJV.SQLite3"
    _write_fixture_corpus(majesty, "Bible", prefix="마제스티")
    _write_fixture_corpus(kjv, "verses", prefix="KJV")

    engine = BibleCitationEngine(majesty, kjv_path=kjv)
    main = resolve_overlay_verse(
        "히브루서 11장 4절",
        label="본문 말씀",
        engine=engine,
    )
    reference = resolve_overlay_verse(
        "요 3:16",
        label="참조 말씀",
        engine=engine,
    )
    bundle = write_obs_overlay_bundle(
        tmp_path / "exports" / "obs_bible_overlay",
        main=main,
        reference=reference,
    )

    assert bundle.width == 480
    assert bundle.height == 720
    main_html = (tmp_path / "exports" / "obs_bible_overlay" / "main.html").read_text(
        encoding="utf-8"
    )
    reference_html = (
        tmp_path / "exports" / "obs_bible_overlay" / "reference.html"
    ).read_text(encoding="utf-8")
    assert 'width="480px"' not in main_html
    assert "--card-width: 480px" in main_html
    assert "히브리서 11:4" in main_html
    assert "마제스티 히브리서 11장 4절 본문" in main_html
    assert "요한복음 3:16" in reference_html
    assert "overflow-wrap: anywhere" in reference_html
    assert (tmp_path / "exports" / "obs_bible_overlay" / "preview.html").is_file()
    assert (tmp_path / "exports" / "obs_bible_overlay" / "README_OBS.txt").is_file()

    metadata = json.loads(
        (tmp_path / "exports" / "obs_bible_overlay" / "overlay.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["cards"]["main"]["source"] == "마제스티"
    assert metadata["cards"]["reference"]["kjv_text"].startswith("KJV")


def test_obs_overlay_rejects_ranges_and_multiple_references(tmp_path) -> None:
    main = resolve_overlay_verse(
        "요 3:16",
        label="본문 말씀",
        text="하나님이 세상을 이처럼 사랑하사",
    )
    reference = resolve_overlay_verse(
        "롬 8:28",
        label="참조 말씀",
        text="모든 것이 합력하여 선을 이루느니라",
    )
    with pytest.raises(OBSOverlayError, match="한 절"):
        resolve_overlay_verse(
            "요 3:16-17",
            label="본문 말씀",
            text="범위",
        )
    with pytest.raises(OBSOverlayError, match="정확히 하나"):
        resolve_overlay_verse(
            "요 3:16과 롬 8:28",
            label="본문 말씀",
            text="두 구절",
        )
    with pytest.raises(OBSOverlayError, match="최소"):
        write_obs_overlay_bundle(
            tmp_path / "too-small",
            main=main,
            reference=reference,
            width=200,
            height=300,
        )


def test_obs_overlay_allows_two_manual_verified_texts_without_a_corpus() -> None:
    main = resolve_overlay_verse(
        "마 4:23",
        label="본문 말씀",
        text="예수께서 온 갈릴리를 두루 다니시며",
    )
    reference = resolve_overlay_verse(
        "사 41:10",
        label="참조 말씀",
        text="<두려워하지 말라> 내가 너와 함께 함이라",
    )

    assert main.source == "사용자 입력"
    assert reference.source == "사용자 입력"
    assert reference.reference == "이사야 41:10"


def test_obs_overlay_cli_writes_project_side_bundle_with_manual_text(tmp_path, capsys) -> None:
    source = tmp_path / "sermon.mp4"
    source.write_bytes(b"fixture-source")
    store = ProjectStore.create(source)

    exit_code = main(
        [
            "obs-overlay",
            str(store.directory),
            "--main-reference",
            "마 4:23",
            "--reference-reference",
            "사 41:10",
            "--main-text",
            "예수께서 온 갈릴리를 두루 다니시며",
            "--reference-text",
            "두려워하지 말라 내가 너와 함께 함이라",
            "--json",
        ]
    )

    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["width"] == 480
    assert Path(output["main_html"]).is_file()
    assert Path(output["reference_html"]).is_file()
    assert store.payload()["stages"]["obs_overlay"]["main_reference"] == "마태복음 4:23"
