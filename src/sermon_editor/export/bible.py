"""Read-only Bible reference resolution for subtitle export.

The sermon transcript remains the source transcript.  When a cue contains a
recognisable Bible reference, this module adds the exact Korean text from the
configured Majesty corpus and records the reference in an audit list.  KJV is
loaded as a parallel key-validation corpus; it is never used as the displayed
Korean text.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import sqlite3
from pathlib import Path
from typing import Iterable

from .srt import SRTCue


class BibleCorpusError(ValueError):
    """Raised when a configured Bible corpus cannot be read safely."""


@dataclass(frozen=True)
class BibleBook:
    number: int
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class BibleReference:
    book_number: int
    book_name: str
    chapter: int
    verse_start: int
    verse_end: int
    raw_text: str
    start: int
    end: int

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.book_number, self.chapter, self.verse_start, self.verse_end)

    @property
    def label(self) -> str:
        suffix = f"-{self.verse_end}" if self.verse_end != self.verse_start else ""
        return f"{self.book_name} {self.chapter}:{self.verse_start}{suffix}"


@dataclass(frozen=True)
class BibleCitation:
    """One resolved reference added to an SRT export."""

    reference: str
    book_number: int
    chapter: int
    verse_start: int
    verse_end: int
    cue_index: int
    source: str
    text: str
    kjv_text: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "reference": self.reference,
            "book_number": self.book_number,
            "chapter": self.chapter,
            "verse_start": self.verse_start,
            "verse_end": self.verse_end,
            "cue_index": self.cue_index,
            "source": self.source,
            "text": self.text,
            "kjv_text": self.kjv_text,
        }


# The corpus files intentionally contain only verse rows, so book metadata is
# kept here.  Aliases include common Korean abbreviations and frequent ASR
# variants (for example "히브루서").
BOOKS: tuple[BibleBook, ...] = (
    BibleBook(1, "창세기", ("창세기", "장세기", "창세", "창")),
    BibleBook(2, "출애굽기", ("출애굽기", "출애굽", "출")),
    BibleBook(3, "레위기", ("레위기", "레")),
    BibleBook(4, "민수기", ("민수기", "민")),
    BibleBook(5, "신명기", ("신명기", "신")),
    BibleBook(6, "여호수아", ("여호수아", "수")),
    BibleBook(7, "사사기", ("사사기", "삿")),
    BibleBook(8, "룻기", ("룻기", "룻")),
    BibleBook(9, "사무엘상", ("사무엘상", "사무엘 상", "삼상")),
    BibleBook(10, "사무엘하", ("사무엘하", "사무엘 하", "삼하")),
    BibleBook(11, "열왕기상", ("열왕기상", "열왕기 상", "왕상")),
    BibleBook(12, "열왕기하", ("열왕기하", "열왕기 하", "왕하")),
    BibleBook(13, "역대상", ("역대상", "역대 상", "대상")),
    BibleBook(14, "역대하", ("역대하", "역대 하", "대하")),
    BibleBook(15, "에스라", ("에스라", "스")),
    BibleBook(16, "느헤미야", ("느헤미야", "느")),
    BibleBook(17, "에스더", ("에스더", "에")),
    BibleBook(18, "욥기", ("욥기", "욥")),
    BibleBook(19, "시편", ("시편", "시")),
    BibleBook(20, "잠언", ("잠언", "잠")),
    BibleBook(21, "전도서", ("전도서", "전")),
    BibleBook(22, "아가", ("아가", "아")),
    BibleBook(23, "이사야", ("이사야", "사")),
    BibleBook(24, "예레미야", ("예레미야", "렘")),
    BibleBook(25, "예레미야애가", ("예레미야애가", "예레미야 애가", "애가", "애")),
    BibleBook(26, "에스겔", ("에스겔", "겔")),
    BibleBook(27, "다니엘", ("다니엘", "단")),
    BibleBook(28, "호세아", ("호세아", "호")),
    BibleBook(29, "요엘", ("요엘", "욜")),
    BibleBook(30, "아모스", ("아모스", "암")),
    BibleBook(31, "오바댜", ("오바댜", "옵")),
    BibleBook(32, "요나", ("요나", "욘")),
    BibleBook(33, "미가", ("미가", "미")),
    BibleBook(34, "나훔", ("나훔", "나")),
    BibleBook(35, "하박국", ("하박국", "합")),
    BibleBook(36, "스바냐", ("스바냐", "습")),
    BibleBook(37, "학개", ("학개", "학")),
    BibleBook(38, "스가랴", ("스가랴", "슥")),
    BibleBook(39, "말라기", ("말라기", "말")),
    BibleBook(40, "마태복음", ("마태복음", "마태 복음", "마태", "마")),
    BibleBook(41, "마가복음", ("마가복음", "마가 복음", "마가", "막")),
    BibleBook(42, "누가복음", ("누가복음", "누가 복음", "누가", "눅")),
    BibleBook(43, "요한복음", ("요한복음", "요한 복음", "요한", "요")),
    BibleBook(44, "사도행전", ("사도행전", "사도 행전", "행")),
    BibleBook(45, "로마서", ("로마서", "롬")),
    BibleBook(46, "고린도전서", ("고린도전서", "고린도 전서", "고전")),
    BibleBook(47, "고린도후서", ("고린도후서", "고린도 후서", "고후")),
    BibleBook(48, "갈라디아서", ("갈라디아서", "갈")),
    BibleBook(49, "에베소서", ("에베소서", "엡")),
    BibleBook(50, "빌립보서", ("빌립보서", "빌")),
    BibleBook(51, "골로새서", ("골로새서", "골")),
    BibleBook(52, "데살로니가전서", ("데살로니가전서", "데살로니가 전서", "살전")),
    BibleBook(53, "데살로니가후서", ("데살로니가후서", "데살로니가 후서", "살후")),
    BibleBook(54, "디모데전서", ("디모데전서", "디모데 전서", "딤전")),
    BibleBook(55, "디모데후서", ("디모데후서", "디모데 후서", "딤후")),
    BibleBook(56, "디도서", ("디도서", "딛")),
    BibleBook(57, "빌레몬서", ("빌레몬서", "몬")),
    BibleBook(58, "히브리서", ("히브리서", "히브리", "히브루서", "히")),
    BibleBook(59, "야고보서", ("야고보서", "약")),
    BibleBook(60, "베드로전서", ("베드로전서", "베드로 전서", "벧전")),
    BibleBook(61, "베드로후서", ("베드로후서", "베드로 후서", "벧후")),
    BibleBook(62, "요한일서", ("요한일서", "요한 일서", "요일")),
    BibleBook(63, "요한이서", ("요한이서", "요한 이서", "요이")),
    BibleBook(64, "요한삼서", ("요한삼서", "요한 삼서", "요삼")),
    BibleBook(65, "유다서", ("유다서", "유")),
    BibleBook(66, "요한계시록", ("요한계시록", "요한 계시록", "계시록", "계")),
)

_BOOK_BY_ALIAS = {
    alias.replace(" ", ""): book
    for book in BOOKS
    for alias in book.aliases
}
_BOOK_PATTERN = "|".join(
    re.escape(alias)
    for book in BOOKS
    for alias in sorted(book.aliases, key=len, reverse=True)
)
_REFERENCE_RE = re.compile(
    rf"(?<![가-힣A-Za-z])(?P<book>{_BOOK_PATTERN})\s*"
    r"(?P<chapter>[0-9]{1,3})\s*(?:장\s*|[:/]\s*)"
    r"(?P<verse_start>[0-9]{1,3})\s*절?"
    r"(?:\s*(?:[-~–—]|부터|에서)\s*(?P<verse_end>[0-9]{1,3})\s*절?)?"
)
_CHAPTER_RE = re.compile(
    rf"(?<![가-힣A-Za-z])(?P<book>{_BOOK_PATTERN})\s*"
    r"(?P<chapter>[0-9]{1,3})\s*장"
)
_STANDALONE_VERSE_RE = re.compile(
    r"(?<![0-9:])(?P<verse_start>[0-9]{1,3})\s*절"
    r"(?:\s*(?:[-~–—]|부터|에서)\s*(?P<verse_end>[0-9]{1,3})\s*절?)?"
)
_KOREAN_TOKEN_RE = re.compile(r"[가-힣A-Za-z]{2,}")
_COMMON_TRANSCRIPT_WORDS = {
    "그런데",
    "그래서",
    "보면",
    "말씀",
    "말씀입니다",
    "절에",
    "장에",
    "여기",
    "어떤",
    "이것",
    "그것",
    "이제",
    "정말",
    "그냥",
    "되어",
    "있으니까",
    "합니다",
}


def parse_bible_references(text: str) -> tuple[BibleReference, ...]:
    """Extract explicit Korean Bible references from transcript text."""

    references: list[BibleReference] = []
    for match in _REFERENCE_RE.finditer(str(text)):
        alias = str(match.group("book")).replace(" ", "")
        book = _BOOK_BY_ALIAS.get(alias)
        if book is None:
            continue
        chapter = int(match.group("chapter"))
        verse_start = int(match.group("verse_start"))
        verse_end = int(match.group("verse_end") or verse_start)
        if verse_end < verse_start:
            continue
        references.append(
            BibleReference(
                book_number=book.number,
                book_name=book.name,
                chapter=chapter,
                verse_start=verse_start,
                verse_end=verse_end,
                raw_text=match.group(0),
                start=match.start(),
                end=match.end(),
            )
        )
    return tuple(references)


def _book_for_alias(alias: str) -> BibleBook | None:
    return _BOOK_BY_ALIAS.get(str(alias).replace(" ", ""))


def _compact_text(value: str) -> str:
    return re.sub(r"[^가-힣A-Za-z0-9]", "", str(value)).lower()


def _text_similarity(query: str, candidate: str) -> float:
    """Score a partial/noisy Korean transcript against a verse text."""

    query_compact = _compact_text(query)
    candidate_compact = _compact_text(candidate)
    if len(query_compact) < 4 or len(candidate_compact) < 4:
        return 0.0
    query_grams = {query_compact[index : index + 2] for index in range(len(query_compact) - 1)}
    candidate_grams = {
        candidate_compact[index : index + 2] for index in range(len(candidate_compact) - 1)
    }
    if not query_grams or not candidate_grams:
        return 0.0
    return len(query_grams & candidate_grams) / len(query_grams)


def _citation_content(text: str) -> str:
    """Remove reference markers before comparing spoken content to a verse."""

    value = _REFERENCE_RE.sub(" ", str(text))
    value = _CHAPTER_RE.sub(" ", value)
    value = _STANDALONE_VERSE_RE.sub(" ", value)
    return value


def _distinctive_token_overlap(query: str, candidate: str) -> int:
    query_tokens = {
        token
        for token in _KOREAN_TOKEN_RE.findall(_citation_content(query))
        if token not in _COMMON_TRANSCRIPT_WORDS
    }
    candidate_tokens = set(_KOREAN_TOKEN_RE.findall(candidate))
    return sum(
        1
        for query_token in query_tokens
        if any(
            len(shorter) >= 2 and shorter in longer
            for shorter, longer in (
                (query_token, candidate_token)
                if len(query_token) <= len(candidate_token)
                else (candidate_token, query_token)
                for candidate_token in candidate_tokens
            )
        )
    )


def _load_rows(path: Path, table: str) -> dict[tuple[int, int, int], str]:
    if not path.is_file():
        raise BibleCorpusError(f"Bible corpus does not exist: {path}")
    try:
        connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
        rows = connection.execute(
            f"SELECT book_number, chapter, verse, text FROM {table}"
        ).fetchall()
    except (OSError, sqlite3.Error) as exc:
        raise BibleCorpusError(f"Could not read Bible corpus {path}: {exc}") from exc
    finally:
        try:
            connection.close()
        except UnboundLocalError:
            pass
    values: dict[tuple[int, int, int], str] = {}
    for book, chapter, verse, text in rows:
        key = (int(book), int(chapter), int(verse))
        value = str(text).strip()
        if key in values:
            raise BibleCorpusError(f"Duplicate Bible verse key in {path}: {key}")
        if not value:
            raise BibleCorpusError(f"Empty Bible verse text in {path}: {key}")
        values[key] = value
    if len(values) < 31_000:
        raise BibleCorpusError(f"Bible corpus is incomplete: {path} ({len(values)} verses)")
    return values


class BibleCitationEngine:
    """Resolve references using Majesty for display and KJV for key audit."""

    def __init__(
        self,
        majesty_path: str | Path,
        *,
        kjv_path: str | Path | None = None,
        include_version_label: bool = True,
        strict_parallel_keys: bool = True,
    ) -> None:
        self.majesty_path = Path(majesty_path).resolve()
        self.kjv_path = Path(kjv_path).resolve() if kjv_path else None
        self.include_version_label = include_version_label
        self.majesty = _load_rows(self.majesty_path, "Bible")
        self.kjv = _load_rows(self.kjv_path, "verses") if self.kjv_path else None
        self._verse_keys_by_number: dict[int, list[tuple[int, int, int]]] = {}
        for key in self.majesty:
            self._verse_keys_by_number.setdefault(key[2], []).append(key)
        if strict_parallel_keys and self.kjv is not None and set(self.majesty) != set(self.kjv):
            missing_in_kjv = len(set(self.majesty) - set(self.kjv))
            missing_in_majesty = len(set(self.kjv) - set(self.majesty))
            raise BibleCorpusError(
                "KJV and Majesty verse keys differ: "
                f"missing_in_kjv={missing_in_kjv}, missing_in_majesty={missing_in_majesty}"
            )

    def resolve(self, reference: BibleReference) -> BibleCitation:
        rows = [
            self.majesty.get((reference.book_number, reference.chapter, verse))
            for verse in range(reference.verse_start, reference.verse_end + 1)
        ]
        if any(value is None for value in rows):
            raise BibleCorpusError(f"Bible reference was not found: {reference.label}")
        text = " ".join(str(value) for value in rows)
        kjv_text = None
        if self.kjv is not None:
            kjv_rows = [
                self.kjv.get((reference.book_number, reference.chapter, verse))
                for verse in range(reference.verse_start, reference.verse_end + 1)
            ]
            if any(value is None for value in kjv_rows):
                raise BibleCorpusError(f"KJV reference was not found: {reference.label}")
            kjv_text = " ".join(str(value) for value in kjv_rows)
        return BibleCitation(
            reference=reference.label,
            book_number=reference.book_number,
            chapter=reference.chapter,
            verse_start=reference.verse_start,
            verse_end=reference.verse_end,
            cue_index=0,
            source="마제스티",
            text=text,
            kjv_text=kjv_text,
        )

    def _infer_reference(
        self,
        *,
        book_number: int,
        chapter: int,
        verse_start: int,
        verse_end: int,
        cue_text: str,
    ) -> BibleReference | None:
        """Infer a verse number mentioned after a chapter-only reference.

        The candidate with the strongest character-ngram overlap wins.  The
        active book/chapter receives a small preference, but a clearly better
        match can correct an earlier ASR chapter mistake.
        """

        candidates: list[tuple[float, tuple[int, int, int]]] = []
        candidate_keys = self._verse_keys_by_number.get(verse_start, [])
        for key in candidate_keys:
            candidate_book, candidate_chapter, _ = key
            candidate_verses = []
            valid = True
            for verse in range(verse_start, verse_end + 1):
                verse_key = (candidate_book, candidate_chapter, verse)
                value = self.majesty.get(verse_key)
                if value is None:
                    valid = False
                    break
                candidate_verses.append(value)
            if not valid:
                continue
            candidate_text = " ".join(candidate_verses)
            overlap = _distinctive_token_overlap(cue_text, candidate_text)
            # Two common words (for example "하나님께서", "내가") can
            # produce an attractive but wrong match. Require at least three
            # distinctive overlaps before a noisy ASR cue becomes a citation.
            if overlap < 3:
                continue
            score = _text_similarity(_citation_content(cue_text), candidate_text)
            if (candidate_book, candidate_chapter) == (book_number, chapter):
                score += 0.025
            candidates.append((score, key))
        if not candidates:
            return None
        score, (candidate_book, candidate_chapter, _) = max(candidates, key=lambda item: item[0])
        if score < 0.16:
            return None
        book = next((item for item in BOOKS if item.number == candidate_book), None)
        if book is None:
            return None
        raw_text = f"{verse_start}절" if verse_end == verse_start else f"{verse_start}-{verse_end}절"
        return BibleReference(
            book_number=candidate_book,
            book_name=book.name,
            chapter=candidate_chapter,
            verse_start=verse_start,
            verse_end=verse_end,
            raw_text=raw_text,
            start=0,
            end=0,
        )

    def annotate_cues(
        self,
        cues: Iterable[SRTCue],
        *,
        deduplicate: bool = True,
    ) -> tuple[list[SRTCue], list[BibleCitation]]:
        """Add exact Majesty text to cues containing explicit references.

        The first occurrence receives the full quotation.  Repeated mentions
        are normalised to the canonical reference but do not duplicate a long
        verse in every subsequent cue.
        """

        cue_list = list(cues)
        annotated: list[SRTCue] = []
        citations: list[BibleCitation] = []
        seen: set[tuple[int, int, int, int]] = set()
        context_book: int | None = None
        context_chapter: int | None = None
        for cue_position, cue in enumerate(cue_list):
            text = cue.text
            references = parse_bible_references(text)
            explicit_spans = [(item.start, item.end) for item in references]
            chapter_contexts: list[tuple[int, int]] = []
            for match in _CHAPTER_RE.finditer(text):
                book = _book_for_alias(match.group("book"))
                if book is not None:
                    chapter_contexts.append((book.number, int(match.group("chapter"))))
            if chapter_contexts:
                context_book, context_chapter = chapter_contexts[-1]
            if references:
                context_book = references[-1].book_number
                context_chapter = references[-1].chapter

            if context_book is not None and context_chapter is not None:
                inference_text = text
                if _STANDALONE_VERSE_RE.search(text):
                    # A spoken quotation commonly starts with "N절에 보면"
                    # and continues over several SRT cues. Include a bounded
                    # look-ahead until another reference starts, without
                    # allowing unrelated sermon text to influence the match.
                    for next_cue in cue_list[cue_position + 1 : cue_position + 7]:
                        if (
                            parse_bible_references(next_cue.text)
                            or _CHAPTER_RE.search(next_cue.text)
                            or _STANDALONE_VERSE_RE.search(next_cue.text)
                        ):
                            break
                        inference_text += " " + next_cue.text
                for match in _STANDALONE_VERSE_RE.finditer(text):
                    if any(start <= match.start() < end for start, end in explicit_spans):
                        continue
                    verse_start = int(match.group("verse_start"))
                    verse_end = int(match.group("verse_end") or verse_start)
                    inferred = self._infer_reference(
                        book_number=context_book,
                        chapter=context_chapter,
                        verse_start=verse_start,
                        verse_end=verse_end,
                        cue_text=inference_text,
                    )
                    if inferred is not None:
                        references += (BibleReference(
                            book_number=inferred.book_number,
                            book_name=inferred.book_name,
                            chapter=inferred.chapter,
                            verse_start=inferred.verse_start,
                            verse_end=inferred.verse_end,
                            raw_text=match.group(0),
                            start=match.start(),
                            end=match.end(),
                        ),)
            additions: list[str] = []
            for reference in references:
                citation = self.resolve(reference)
                citation = BibleCitation(**{**citation.to_dict(), "cue_index": cue.index})
                text = text.replace(reference.raw_text, reference.label, 1)
                if not deduplicate or reference.key not in seen:
                    label = "【마제스티】 " if self.include_version_label else ""
                    additions.append(f"{reference.label}\n{label}{citation.text}")
                    citations.append(citation)
                    seen.add(reference.key)
            if additions:
                text = text.rstrip() + "\n" + "\n".join(additions)
            annotated.append(SRTCue(cue.index, cue.start, cue.end, text))
        return annotated, citations
