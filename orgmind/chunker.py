import re
from typing import Any

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE

_BOUNDARY_RE = re.compile(r"[\n.!?؟؛。]")

# ---------------------------------------------------------------------------
# Structure-aware splitting for laws / bylaws.
#
# A line that STARTS with «ماده <number>» (or تبصره / فصل; «مکرر» is supported) followed by a
# separator (- – — : . ) ـ) or the end of the line is treated as a heading.
# Requiring the separator avoids splitting on wrapped lines such as
# «ماده ۵ این قانون ...» that merely reference an article.
# ---------------------------------------------------------------------------
_UNITS = "یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه"
_TEENS = "ده|یازده|دوازده|سیزده|چهارده|پانزده|شانزده|هفده|هجده|نوزده"
_TENS = "بیست|سی|چهل|پنجاه|شصت|هفتاد|هشتاد|نود"
# «بیست و یک»، «سی و پنج» ... are accepted besides single words and digits.
_NUMBER_WORDS = (
    rf"(?:(?:{_TENS})(?:[ \t]+و[ \t]+(?:{_UNITS}))?|{_TEENS}|{_UNITS}|واحده)"
)
_HEADING_RE = re.compile(
    r"^[ \t]*(?P<kind>ماده|مادّه|تبصره|فصل)[ \t]*"
    r"(?P<num>[0-9۰-۹٠-٩]+|" + _NUMBER_WORDS + r")"
    r"(?:[ \t]+(?P<suffix>مکرر|مکرّر))?"
    r"(?=[ \t]*(?:[-–—:.)ـ]|$))",
    re.MULTILINE,
)
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_WORD_VALUES = {
    **{w: i for i, w in enumerate(_UNITS.split("|"), start=1)},
    **{w: i for i, w in enumerate(_TEENS.split("|"), start=10)},
    **{w: v for w, v in zip(_TENS.split("|"), (20, 30, 40, 50, 60, 70, 80, 90), strict=True)},
}


def _words_to_number(text: str) -> str:
    """«بیست و یک» -> «21»; «سه» -> «3»; digits / «واحده» are returned unchanged."""
    cleaned = " ".join(text.translate(_DIGITS).split())
    if cleaned.isdigit():
        return cleaned
    total = 0
    for part in cleaned.split(" و "):
        value = _WORD_VALUES.get(part.strip())
        if value is None:
            return cleaned  # e.g. «واحده»
        total += value
    return str(total)


def _heading_label(match: re.Match, current_article: str | None) -> tuple[str, str | None]:
    """Return (label for this segment, updated current article label)."""
    kind = "ماده" if match.group("kind") in ("ماده", "مادّه") else match.group("kind")
    number = _words_to_number(match.group("num"))  # «ماده سه» -> «ماده 3»; «واحده» stays
    if match.group("suffix"):
        number = f"{number} مکرر"
    own = f"{kind} {number}"
    if kind == "ماده":
        return own, own
    if kind == "تبصره" and current_article:
        return f"{current_article}، {own}", current_article
    return own, current_article


def _split_by_headings(
    text: str, carried_label: str | None, carried_article: str | None
) -> tuple[list[tuple[str | None, bool, str]], str | None, str | None]:
    """Split one unit's text at article headings.

    Returns (segments, last_label, last_article) where each segment is
    (label, starts_with_heading, text).
    """
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [(carried_label, False, text)], carried_label, carried_article

    segments: list[tuple[str | None, bool, str]] = []
    label, article = carried_label, carried_article

    head = text[: matches[0].start()].strip()
    if head:
        segments.append((label, False, head))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        label, article = _heading_label(match, article)
        body = text[match.start():end].strip()
        if body:
            segments.append((label, True, body))
    return segments, label, article


def _combine_labels(unit_label: str | None, article_label: str | None) -> str | None:
    if unit_label and article_label:
        return f"{unit_label} › {article_label}"
    return article_label or unit_label


def _choose_end(text: str, start: int, proposed_end: int) -> int:
    """Prefer a paragraph/sentence boundary without creating tiny chunks."""
    if proposed_end >= len(text):
        return len(text)
    floor = start + int((proposed_end - start) * 0.65)
    candidates = [m.end() for m in _BOUNDARY_RE.finditer(text, floor, proposed_end)]
    if candidates:
        return candidates[-1]
    space = text.rfind(" ", floor, proposed_end)
    return space if space > floor else proposed_end


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    while start < len(text):
        proposed_end = min(start + chunk_size, len(text))
        end = _choose_end(text, start, proposed_end)
        if end <= start:
            end = proposed_end
        content = text[start:end].strip()
        if content:
            pieces.append(content)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Avoid starting the next chunk in the middle of a word.
        next_space = text.find(" ", next_start, min(next_start + 40, len(text)))
        start = next_space + 1 if next_space >= 0 else next_start
    return pieces


def chunk_units(
    units: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split extracted units while retaining page/sheet/section provenance.

    Legal-style headings («ماده N», «تبصره N») start new chunks, and the article
    label is stored in ``section_label``. The label carries over page breaks, and
    chunks that do not begin with their heading get it prepended so the article
    number stays searchable.
    """
    if chunk_size < 200:
        raise ValueError("chunk_size باید حداقل ۲۰۰ نویسه باشد.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap باید صفر یا کمتر از chunk_size باشد.")

    chunks: list[dict[str, Any]] = []
    carried_label: str | None = None
    carried_article: str | None = None

    for unit_index, unit in enumerate(units):
        text = (unit.get("text") or "").strip()
        if not text:
            continue

        segments, carried_label, carried_article = _split_by_headings(
            text, carried_label, carried_article
        )

        for article_label, starts_with_heading, segment_text in segments:
            section_label = _combine_labels(unit.get("section_label"), article_label)
            for piece_index, piece in enumerate(_split_text(segment_text, chunk_size, overlap)):
                content = piece
                if article_label and not (starts_with_heading and piece_index == 0):
                    content = f"[{article_label}]\n{piece}"
                chunks.append({
                    "chunk_index": len(chunks),
                    "unit_index": unit_index,
                    "page_number": unit.get("page_number"),
                    "section_label": section_label,
                    "content": content,
                    "extraction_method": unit.get("extraction_method", "text"),
                })
    return chunks
