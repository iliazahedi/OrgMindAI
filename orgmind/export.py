"""Export an answer with its sources to Markdown or Word (RTL)."""
from __future__ import annotations

from io import BytesIO
from typing import Any

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

CONFIDENCE_LABELS = {"high": "زیاد", "medium": "متوسط", "low": "کم", "unknown": "نامشخص"}


def _location(source: dict[str, Any]) -> str:
    parts = []
    if source.get("page_number") is not None:
        parts.append(f"صفحه {source['page_number']}")
    if source.get("section_label"):
        parts.append(str(source["section_label"]))
    return " — ".join(parts) or "محل دقیق ثبت نشده"


def answer_to_markdown(question: str, result: dict[str, Any], organization: str = "") -> str:
    lines = ["# پرسش و پاسخ OrgMind AI", ""]
    if organization:
        lines += [f"**سازمان:** {organization}", ""]
    lines += ["## سؤال", question, "", "## پاسخ", result.get("answer", ""), ""]
    if result.get("confidence"):
        lines += [f"**اطمینان بازیابی:** {CONFIDENCE_LABELS.get(result['confidence'], result['confidence'])}", ""]
    for warning in result.get("warnings", []):
        lines.append(f"> ⚠ {warning}")
    if result.get("warnings"):
        lines.append("")
    if result.get("sources"):
        lines += ["## منابع", ""]
        for source in result["sources"]:
            lines += [
                f"### [{source['source_id']}] {source['title']} — {_location(source)}",
                "",
                source.get("excerpt", ""),
                "",
            ]
    return "\n".join(lines).strip() + "\n"


def _rtl(paragraph) -> None:
    properties = paragraph._p.get_or_add_pPr()
    properties.append(OxmlElement("w:bidi"))
    for run in paragraph.runs:
        run_properties = run._r.get_or_add_rPr()
        run_properties.append(OxmlElement("w:rtl"))
        fonts = run_properties.find(qn("w:rFonts"))
        if fonts is None:
            fonts = OxmlElement("w:rFonts")
            run_properties.append(fonts)
        fonts.set(qn("w:cs"), "Tahoma")


def _add(document, text: str, *, style: str | None = None, bold: bool = False, size: int | None = None):
    paragraph = document.add_paragraph(style=style)
    run = paragraph.add_run(text)
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    _rtl(paragraph)
    return paragraph


def answer_to_docx(question: str, result: dict[str, Any], organization: str = "") -> bytes:
    """Return a .docx file (as bytes) with the answer and its sources, right-to-left."""
    document = Document()
    _add(document, "پرسش و پاسخ OrgMind AI", bold=True, size=18)
    if organization:
        _add(document, f"سازمان: {organization}")
    _add(document, "سؤال", bold=True, size=14)
    _add(document, question)
    _add(document, "پاسخ", bold=True, size=14)
    _add(document, result.get("answer", ""))
    if result.get("confidence"):
        _add(document, f"اطمینان بازیابی: {CONFIDENCE_LABELS.get(result['confidence'], result['confidence'])}")
    for warning in result.get("warnings", []):
        _add(document, f"هشدار: {warning}")
    if result.get("sources"):
        _add(document, "منابع", bold=True, size=14)
        for source in result["sources"]:
            _add(document, f"[{source['source_id']}] {source['title']} — {_location(source)}", bold=True)
            _add(document, source.get("excerpt", ""))
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
