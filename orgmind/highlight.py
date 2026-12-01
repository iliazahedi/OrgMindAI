"""Highlight the question's words inside a source excerpt (safe HTML)."""
from __future__ import annotations

import html
import re

from .database import query_terms
from .stemming import prefix_stem

_MARK_OPEN = "<mark>"
_MARK_CLOSE = "</mark>"
# Letters that appear in several encodings; the excerpt is raw (display) text.
_VARIANTS = {
    "ی": "[یيى]", "ک": "[کك]", "ه": "[هۀةھ]", "و": "[وؤ]", "ا": "[اإأٱ]",
}
_DIACRITICS = "[\u064B-\u065F\u0670\u0640]*"
_DIGIT_CLASSES = {str(i): f"[{i}{chr(0x06F0 + i)}{chr(0x0660 + i)}]" for i in range(10)}


def _pattern_for(word: str, *, prefix: bool) -> str:
    parts = []
    for char in word:
        if char in _DIGIT_CLASSES:
            parts.append(_DIGIT_CLASSES[char])
        else:
            parts.append(_VARIANTS.get(char, re.escape(char)))
    body = _DIACRITICS.join(parts)
    # Persian letters may continue a word, so prefix matches extend to the word end.
    return body + (r"[\w\u200c]*" if prefix else "")


def highlight_html(text: str, question: str, max_marks: int = 60) -> str:
    """Return ``text`` as HTML-escaped markup with question words wrapped in <mark>.

    The excerpt comes from user documents, so it is always escaped; only the
    <mark> tags added here are markup.
    """
    phrases, tokens = query_terms(question)
    patterns = [
        _pattern_for(kind, prefix=False) + r"\s*" + _pattern_for(number, prefix=False)
        for kind, number in phrases
    ]
    for token in tokens:
        stem_ = prefix_stem(token)
        patterns.append(_pattern_for(stem_ or token, prefix=bool(stem_)))
    if not patterns:
        return html.escape(text)
    regex = re.compile("|".join(sorted(patterns, key=len, reverse=True)))

    pieces, position, marks = [], 0, 0
    for match in regex.finditer(text):
        if marks >= max_marks:
            break
        if match.start() == match.end():
            continue
        pieces.append(html.escape(text[position:match.start()]))
        pieces.append(_MARK_OPEN + html.escape(match.group(0)) + _MARK_CLOSE)
        position = match.end()
        marks += 1
    pieces.append(html.escape(text[position:]))
    return "".join(pieces)
