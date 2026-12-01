"""Check an AI answer against the sources it was given (no second model call)."""
from __future__ import annotations

import re
from typing import Any

from .normalization import normalize_persian

_CITATION = re.compile(r"\[\s*S(\d+)\s*\]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d)[,٬،](?=\d{3}\b)")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+\s*[).\-:]\s*")


def _numbers(text: str) -> set[str]:
    cleaned = _THOUSANDS.sub("", normalize_persian(text))
    return set(_NUMBER.findall(cleaned))


def verify_answer(
    answer: str, sources: list[dict[str, Any]], question: str = ""
) -> dict[str, Any]:
    """Return citation and number checks for an answer.

    * ``cited``              – source ids the answer refers to, in order of appearance
    * ``unknown_citations``  – ids such as [S9] that do not exist (invented sources)
    * ``uncited``            – the answer contains no citation at all
    * ``unverified_numbers`` – numbers in the answer that appear in none of the cited
                               sources nor in the question (possible hallucination)
    """
    valid = {s["source_id"] for s in sources}
    cited: list[str] = []
    for number in _CITATION.findall(answer or ""):
        source_id = f"S{number}"
        if source_id not in cited:
            cited.append(source_id)
    unknown = [c for c in cited if c not in valid]

    body = _LIST_MARKER.sub("", _CITATION.sub(" ", answer or ""))
    evidence_ids = [c for c in cited if c in valid] or sorted(valid)
    evidence_text = " ".join(
        f"{s.get('section_label') or ''} {s.get('excerpt') or ''}"
        for s in sources if s["source_id"] in evidence_ids
    )
    allowed = _numbers(evidence_text) | _numbers(question)
    unverified = sorted(
        (n for n in _numbers(body) if n not in allowed),
        key=lambda n: (len(n), n),
    )
    return {
        "cited": cited,
        "unknown_citations": unknown,
        "uncited": not cited,
        "unverified_numbers": unverified,
    }


def describe_verification(report: dict[str, Any]) -> list[str]:
    """Persian warnings for a verify_answer() report."""
    warnings = []
    if report["unknown_citations"]:
        warnings.append(
            "پاسخ به منبعی ارجاع داده که وجود ندارد: " + "، ".join(report["unknown_citations"])
            + ". این پاسخ را معتبر ندان."
        )
    if report["uncited"]:
        warnings.append("پاسخ هیچ ارجاعی به منبع ندارد؛ حتماً با منابع زیر تطبیق بده.")
    if report["unverified_numbers"]:
        warnings.append(
            "این عددها در منابع بازیابی‌شده پیدا نشدند و ممکن است ساختگی باشند: "
            + "، ".join(report["unverified_numbers"][:8])
        )
    return warnings
