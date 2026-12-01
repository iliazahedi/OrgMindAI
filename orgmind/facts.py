"""Extract deadlines, amounts, percentages and dates from a document (no AI model).

A regulation hides its numbers in prose: «ظرف سه روز کاری»، «جریمه ۲ درصد»،
«۵۰۰٬۰۰۰ ریال». This module lists every such number with its sentence, section and
page, and tags the sentence as obligation / prohibition / permission. Because it uses
patterns only, the result is deterministic and can be audited line by line.
"""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

from .chunker import _TENS, _TEENS, _UNITS, _words_to_number
from .database import database_connection, initialize_database
from .normalization import normalize_persian

_NUMBER_WORD = rf"(?:(?:{_TENS})(?:\s+و\s+(?:{_UNITS}))?|{_TEENS}|{_UNITS})"
_NUMBER = rf"(?:\d[\d,٬،]*(?:\.\d+)?|{_NUMBER_WORD})"
_DURATION = re.compile(
    rf"(?<![\w.])(?P<num>{_NUMBER})\s*(?P<unit>روز|ماه|سال|ساعت|هفته|دقیقه)"
    r"(?:\s*(?P<kind>کاری|تقویمی|شمسی|متوالی))?(?![\w])"
)
_MONEY = re.compile(
    r"(?<![\w.])(?P<num>\d[\d,٬،]*(?:\.\d+)?)\s*(?P<scale>میلیارد|میلیون|هزار)?\s*(?P<unit>ریال|تومان|دلار|یورو)(?![\w])"
)
_PERCENT = re.compile(rf"(?<![\w.])(?P<num>{_NUMBER})\s*(?:درصد|%|٪)")
_DATE = re.compile(r"(?<!\d)(?P<y>1[3-5]\d{2})/(?P<m>\d{1,2})/(?P<d>\d{1,2})(?!\d)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!؟?؛])\s+|\n+")
_SCALES = {"هزار": 10**3, "میلیون": 10**6, "میلیارد": 10**9}

_MODALITY = (
    ("prohibition", re.compile(r"ممنوع|مجاز\s+نیست|نباید|حق\s+ندارد|مجاز\s+نمی")),
    ("obligation", re.compile(r"\bباید\b|موظف|ملزم|مکلف|الزامی")),
    ("permission", re.compile(r"می‌تواند|می\u200cتوانند|مجاز\s+است|حق\s+دارد|اختیار\s+دارد")),
)
MODALITY_LABELS = {"obligation": "الزام", "prohibition": "ممنوعیت", "permission": "اجازه", "": ""}
KIND_LABELS = {"duration": "مدت / مهلت", "money": "مبلغ", "percent": "درصد", "date": "تاریخ"}
MAX_CONTEXT_CHARS = 260


def _free(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    """True if ``span`` does not overlap text already claimed by another fact."""
    return not any(span[0] < end and start < span[1] for start, end in taken)


def _to_number(text: str) -> float | None:
    cleaned = re.sub(r"[,٬،]", "", text.strip())
    try:
        return float(cleaned)
    except ValueError:
        converted = _words_to_number(cleaned)
        return float(converted) if converted.isdigit() else None


def _modality(sentence: str) -> str:
    for name, pattern in _MODALITY:
        if pattern.search(sentence):
            return name
    return ""


def extract_facts_from_text(text: str) -> list[dict[str, Any]]:
    """Facts found in one text: kind, value, unit, qualifier, sentence, modality."""
    facts: list[dict[str, Any]] = []
    for sentence in _SENTENCE_SPLIT.split(normalize_persian(text)):
        sentence = sentence.strip()
        if not sentence:
            continue
        context = sentence if len(sentence) <= MAX_CONTEXT_CHARS else sentence[:MAX_CONTEXT_CHARS] + "…"
        modality = _modality(sentence)
        taken: list[tuple[int, int]] = []

        for match in _MONEY.finditer(sentence):
            value = _to_number(match["num"])
            if value is not None:
                value *= _SCALES.get(match["scale"] or "", 1)
            taken.append(match.span())
            facts.append({"kind": "money", "value": value, "unit": match["unit"],
                          "qualifier": "", "text": match.group(0).strip(),
                          "context": context, "modality": modality})
        for match in _DATE.finditer(sentence):
            if _free(match.span(), taken):
                taken.append(match.span())
                facts.append({"kind": "date", "value": None, "unit": "",
                              "qualifier": "", "text": match.group(0),
                              "context": context, "modality": modality})
        for match in _PERCENT.finditer(sentence):
            if _free(match.span(), taken):
                taken.append(match.span())
                facts.append({"kind": "percent", "value": _to_number(match["num"]), "unit": "درصد",
                              "qualifier": "", "text": match.group(0).strip(),
                              "context": context, "modality": modality})
        for match in _DURATION.finditer(sentence):
            if _free(match.span(), taken):
                taken.append(match.span())
                facts.append({"kind": "duration", "value": _to_number(match["num"]), "unit": match["unit"],
                              "qualifier": match["kind"] or "", "text": match.group(0).strip(),
                              "context": context, "modality": modality})
    return facts


def extract_document_facts(
    organization_id: str, document_id: str, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Facts of a whole document in reading order, each with its section and page."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT page_number, section_label, content FROM chunks "
            "WHERE document_id = ? AND organization_id = ? ORDER BY chunk_index",
            (document_id, organization_id),
        ).fetchall()
    facts, seen = [], set()
    for row in rows:
        for fact in extract_facts_from_text(row["content"]):
            key = (row["section_label"], fact["context"], fact["text"])
            if key in seen:       # overlapping chunks repeat the same sentence
                continue
            seen.add(key)
            facts.append({**fact, "section_label": row["section_label"], "page_number": row["page_number"]})
    return facts


def facts_to_csv(facts: list[dict[str, Any]]) -> str:
    """CSV with a BOM so that Excel shows Persian correctly."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["نوع", "مقدار", "واحد", "قید", "عبارت", "الزام/ممنوعیت/اجازه", "بخش", "صفحه", "جمله"])
    for f in facts:
        writer.writerow([
            KIND_LABELS.get(f["kind"], f["kind"]), "" if f["value"] is None else f["value"], f["unit"],
            f["qualifier"], f["text"], MODALITY_LABELS.get(f["modality"], ""),
            f.get("section_label") or "", f.get("page_number") or "", f["context"],
        ])
    return "\ufeff" + buffer.getvalue()
