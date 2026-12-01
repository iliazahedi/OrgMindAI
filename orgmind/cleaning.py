"""Remove running headers, footers, page numbers and repeated watermarks.

PDF extraction keeps every line of every page. A line such as «www.example.ir»
or «- 12 -» that appears on most pages is not content: it pollutes search
(every page "matches" the watermark) and wastes the prompt budget. Lines are
compared after normalization. Lines that are identical on many pages are removed;
page-number lines («12», «- 12 -», «صفحه 12», «12 از 300») are removed even though
the number changes. Other lines that merely look alike («ردیف 1 ...», «ماده 5 ...»)
are kept, and legal headings are never removed.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .normalization import normalize_persian

_DIGITS = re.compile(r"\d+")
_EDGE_PUNCT = re.compile(r"^[\s\-–—_.·•|/\\:*]+|[\s\-–—_.·•|/\\:*]+$")
_PROTECTED = re.compile(r"^(ماده|مادّه|تبصره|فصل|بند)\b")


_PAGE_NUMBER_KEY = re.compile(r"^(?:(?:صفحه|page|p)\s*)?#(?:\s*(?:/|از|of)\s*#)?$")


def _line_key(line: str) -> str:
    """Normalized text of a line; page-number lines collapse to «#»."""
    text = normalize_persian(line).lower()
    text = _EDGE_PUNCT.sub("", text)
    text = " ".join(text.split())
    masked = _DIGITS.sub("#", text)
    return "#" if _PAGE_NUMBER_KEY.match(masked) else text


def strip_repeated_lines(
    units: list[dict[str, Any]],
    *,
    min_units: int = 4,
    min_ratio: float = 0.5,
    max_line_chars: int = 90,
) -> tuple[list[dict[str, Any]], list[tuple[str, int]]]:
    """Return (cleaned units, [(example line, pages it was removed from), ...]).

    Only lines that occur on at least ``min_ratio`` of the units (and at least
    ``min_units`` units) are removed. Inputs are not modified.
    """
    total = len(units)
    if total < min_units:
        return units, []

    per_unit_keys: list[set[str]] = []
    for unit in units:
        keys = set()
        for line in (unit.get("text") or "").splitlines():
            stripped = line.strip()
            if not stripped or len(stripped) > max_line_chars:
                continue
            key = _line_key(stripped)
            if key and not _PROTECTED.match(key):
                keys.add(key)
        per_unit_keys.append(keys)

    counts: Counter[str] = Counter()
    for keys in per_unit_keys:
        counts.update(keys)

    threshold = max(min_units, math.ceil(total * min_ratio))
    noisy = {key for key, count in counts.items() if count >= threshold}
    if not noisy:
        return units, []

    removed_examples: dict[str, tuple[str, int]] = {}
    cleaned: list[dict[str, Any]] = []
    for unit in units:
        kept_lines = []
        for line in (unit.get("text") or "").splitlines():
            stripped = line.strip()
            key = _line_key(stripped) if stripped and len(stripped) <= max_line_chars else ""
            if key in noisy:
                example, count = removed_examples.get(key, (stripped, 0))
                removed_examples[key] = (example, count + 1)
                continue
            kept_lines.append(line)
        new_unit = dict(unit)
        new_unit["text"] = "\n".join(kept_lines).strip()
        cleaned.append(new_unit)

    report = sorted(removed_examples.values(), key=lambda item: -item[1])
    return cleaned, report
