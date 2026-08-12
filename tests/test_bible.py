from __future__ import annotations

import sqlite3

from sermon_editor.export.bible import BibleCitationEngine, parse_bible_references
from sermon_editor.export.srt import SRTCue


def _write_fixture_corpus(path, table: str, *, prefix: str) -> None:
    connection = sqlite3.connect(path)
    connection.execute(f"CREATE TABLE {table} (book_number INTEGER, chapter INTEGER, verse INTEGER, text TEXT)")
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


def test_parse_bible_reference_handles_korean_asr_variant_and_range() -> None:
    references = parse_bible_references("장세기 4장 1절과 히브루서 11장 4절부터 5절을 보십시오. 요 3:16도 함께 읽습니다.")
    assert [(item.book_number, item.chapter, item.verse_start, item.verse_end) for item in references] == [
        (1, 4, 1, 1),
        (58, 11, 4, 5),
        (43, 3, 16, 16),
    ]
    assert references[1].label == "히브리서 11:4-5"


def test_bible_engine_adds_majesty_text_and_keeps_kjv_as_audit(tmp_path) -> None:
    majesty = tmp_path / "마제스티.bbl.mybible"
    kjv = tmp_path / "KJV.SQLite3"
    _write_fixture_corpus(majesty, "Bible", prefix="마제스티")
    _write_fixture_corpus(kjv, "verses", prefix="KJV")

    engine = BibleCitationEngine(majesty, kjv_path=kjv)
    cues, citations = engine.annotate_cues(
        [SRTCue(1, 0.0, 2.0, "히브루서 11장 4절에 기록된 말씀입니다.")]
    )

    assert "히브리서 11:4" in cues[0].text
    assert "【마제스티】 마제스티 히브리서 11장 4절 본문" in cues[0].text
    assert len(citations) == 1
    assert citations[0].kjv_text == "KJV 히브리서 11장 4절 본문"


def test_bible_engine_deduplicates_repeated_references(tmp_path) -> None:
    majesty = tmp_path / "마제스티.bbl.mybible"
    _write_fixture_corpus(majesty, "Bible", prefix="마제스티")
    engine = BibleCitationEngine(majesty)
    cues, citations = engine.annotate_cues(
        [
            SRTCue(1, 0.0, 1.0, "요 3:16을 읽습니다."),
            SRTCue(2, 1.0, 2.0, "다시 요한복음 3장 16절을 말합니다."),
        ]
    )

    assert len(citations) == 1
    assert "【마제스티】" in cues[0].text
    assert "【마제스티】" not in cues[1].text


def test_bible_engine_infers_standalone_verse_after_chapter_context(tmp_path) -> None:
    majesty = tmp_path / "마제스티.bbl.mybible"
    _write_fixture_corpus(majesty, "Bible", prefix="마제스티")
    connection = sqlite3.connect(majesty)
    connection.execute(
        "UPDATE Bible SET text=? WHERE book_number=1 AND chapter=4 AND verse=1",
        ("아담이 자기 아내 이브를 알매 그녀가 수태하여 가인을 낳고",),
    )
    connection.commit()
    connection.close()

    engine = BibleCitationEngine(majesty)
    cues, citations = engine.annotate_cues(
        [
            SRTCue(1, 0.0, 1.0, "창세기 4장"),
            SRTCue(2, 1.0, 3.0, "1절에 보면 아담이 자기 아내 이불을 알매 그녀가 수퇴하여 가인을 낳고"),
        ]
    )

    assert len(citations) == 1
    assert citations[0].reference == "창세기 4:1"
    assert "【마제스티】 아담이 자기 아내 이브를 알매 그녀가 수태하여 가인을 낳고" in cues[1].text
