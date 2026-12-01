"""Quality gate for extracted text.

Why this exists: some PDFs have no usable text layer (custom font encodings,
watermark-only pages). Extractors then return control characters or the same
watermark on every page, and a naive pipeline happily "indexes" it. These
helpers detect that so ingestion can fall back to OCR, skip bad pages, or
refuse the document with a clear explanation.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

MIN_PAGE_CHARS = 25          # below this a page is "short" -> worth an OCR attempt
MIN_EMPTY_CHARS = 8          # below this (non-space chars) a page is effectively empty
GARBLED_CONTROL_RATIO = 0.20
GLUED_AVG_TOKEN_LEN = 15.0

# Document-level thresholds
UNREADABLE_READABLE_RATIO = 0.20    # below this -> refuse the document
PARTIAL_READABLE_RATIO = 0.90       # below this -> index with a warning
MIN_UNITS_FOR_DUPLICATE_CHECK = 5
DUPLICATE_DISTINCT_RATIO = 0.20     # fewer distinct pages than this -> junk

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]")
_PERSIAN_WORD = re.compile(r"[\u0600-\u06ff]+")


def text_metrics(text: str) -> dict[str, float]:
    """Cheap numeric profile of a piece of extracted text."""
    compact = [c for c in text if not c.isspace()]
    total = max(1, len(compact))
    controls = len(_CONTROL.findall(text))
    alpha = sum(1 for c in compact if c.isalpha())
    words = _PERSIAN_WORD.findall(unicodedata.normalize("NFKC", text))
    avg_word = sum(map(len, words)) / len(words) if words else 0.0
    return {
        "chars": float(len(text.strip())),
        "control_ratio": controls / total,
        "alpha_ratio": alpha / total,
        "avg_persian_word_len": avg_word,
    }


def classify_page(text: str) -> str:
    """Return 'empty', 'garbled', 'short', 'suspect' (words glued together) or 'ok'.

    * ``empty``   – almost nothing (e.g. only a page number): worthless, retry with OCR
    * ``garbled`` – control characters / broken encoding: worthless, retry with OCR
    * ``short``   – a little real text (a title slide, a small table): keep it, but
                    OCR may still find more
    """
    stripped = (text or "").strip()
    non_space = len("".join(stripped.split()))
    m = text_metrics(stripped) if stripped else None
    if m and m["control_ratio"] >= GARBLED_CONTROL_RATIO:
        return "garbled"
    if non_space < MIN_EMPTY_CHARS:
        return "empty"
    if len(stripped) < MIN_PAGE_CHARS:
        return "short"
    if m["avg_persian_word_len"] >= GLUED_AVG_TOKEN_LEN:
        return "suspect"
    return "ok"


def classify_unit(text: str) -> str:
    """Lenient check for non-PDF units (Word sections, sheets, CSV, text).

    Short content is legitimate there, so only truly empty or garbled units
    are rejected.
    """
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if text_metrics(stripped)["control_ratio"] >= GARBLED_CONTROL_RATIO:
        return "garbled"
    return "ok"


def assess_units(units: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Judge a whole document from its extracted units (pages/sheets/...).

    Each unit may carry ``quality`` (set by the extractor); if absent it is
    classified here. Returns a report with a verdict:

    * ``ok``         – everything readable
    * ``partial``    – some pages unreadable; index the rest, warn the user
    * ``unreadable`` – nothing usable; do not index
    """
    units = list(units)
    total = len(units)
    if total == 0:
        return {"verdict": "unreadable", "total": 0, "good_units": [],
                "bad_pages": [], "suspect_pages": [], "reason": "no_text"}

    good, bad_pages, suspect_pages = [], [], []
    for index, unit in enumerate(units, start=1):
        label = unit.get("page_number") or unit.get("section_label") or index
        quality = unit.get("quality") or classify_unit(unit.get("text", ""))
        if quality in ("empty", "garbled"):
            bad_pages.append(label)
            continue
        if quality == "suspect":
            suspect_pages.append(label)
        good.append(unit)

    # Watermark-only documents: many pages, almost no distinct text.
    # Only meaningful for PDFs (the extractor tags those units with "quality").
    reason = None
    is_pdf = any("quality" in unit for unit in units)
    if is_pdf and total >= MIN_UNITS_FOR_DUPLICATE_CHECK and good:
        distinct = len({" ".join(u["text"].split()) for u in good})
        if distinct / len(good) < DUPLICATE_DISTINCT_RATIO:
            return {"verdict": "unreadable", "total": total, "good_units": [],
                    "bad_pages": bad_pages, "suspect_pages": suspect_pages,
                    "reason": "duplicate_pages"}

    readable_ratio = len(good) / total
    if readable_ratio < UNREADABLE_READABLE_RATIO:
        verdict, reason = "unreadable", "mostly_unreadable"
    elif readable_ratio < PARTIAL_READABLE_RATIO:
        verdict, reason = "partial", "some_pages_unreadable"
    else:
        verdict = "ok"
        if bad_pages:
            reason = "few_pages_unreadable"
    return {"verdict": verdict, "total": total, "good_units": good,
            "bad_pages": bad_pages, "suspect_pages": suspect_pages,
            "reason": reason}


def _page_list(pages: list, limit: int = 12) -> str:
    shown = ", ".join(str(p) for p in pages[:limit])
    return shown + (f" و {len(pages) - limit} مورد دیگر" if len(pages) > limit else "")


def describe_report(report: dict[str, Any]) -> list[str]:
    """Human-readable (Persian) warnings for a report from assess_units()."""
    out: list[str] = []
    if report["verdict"] == "unreadable":
        if report.get("reason") == "duplicate_pages":
            out.append(
                "تقریباً همهٔ صفحات این فایل متن یکسان دارند (احتمالاً فقط یک واترمارک "
                "یا لایهٔ متنی خراب). متن واقعی کتاب قابل خواندن نیست؛ برای استفاده باید OCR فعال باشد."
            )
        else:
            out.append(
                "متن قابل‌اعتمادی از این فایل استخراج نشد (احتمالاً اسکن تصویری یا قلم با کدگذاری خراب). "
                "Tesseract و داده زبان فارسی (fas) را نصب کن تا OCR انجام شود."
            )
        return out
    if report["bad_pages"]:
        out.append(
            f"{len(report['bad_pages'])} صفحه از {report['total']} صفحه متن قابل‌خواندن نداشت و ثبت نشد "
            f"(تصویر، نمودار، صفحهٔ خالی یا کدگذاری خراب؛ صفحه‌ها: {_page_list(report['bad_pages'])}). "
            "برای پوشش آن‌ها OCR لازم است."
        )
    if report["suspect_pages"]:
        out.append(
            f"در {len(report['suspect_pages'])} صفحه کلمه‌ها به‌هم چسبیده‌اند و جست‌وجو روی آن‌ها دقیق نیست "
            f"(صفحه‌ها: {_page_list(report['suspect_pages'])})."
        )
    return out
