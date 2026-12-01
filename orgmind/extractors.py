"""Extract text from PDF, DOCX, XLSX/CSV, plain text, and image files.

OCR is optional. To OCR scanned PDFs/images, install Tesseract separately,
install its Persian language data (fas), and install the Python OCR extras.
"""
from __future__ import annotations

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import OCR_MAX_PAGES, OCR_PREPROCESS, OCR_SCALE, OCR_WORKERS, SUPPORTED_EXTENSIONS
from .normalization import repair_extracted_text
from .quality import classify_page


class ExtractionError(RuntimeError):
    pass


def _resolve_ocr_language(warnings: list[str]) -> str | None:
    """Find out once whether Tesseract works and which languages it has."""
    try:
        from PIL import Image  # noqa: F401
        import pytesseract
    except ImportError:
        warnings.append("OCR در دسترس نیست؛ Pillow و pytesseract نصب نشده‌اند.")
        return None

    tesseract_cmd = os.getenv("TESSERACT_CMD")
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    try:
        languages = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # pragma: no cover - depends on local Tesseract install
        warnings.append(f"برنامه Tesseract پیدا یا اجرا نشد: {exc}")
        return None

    if "fas" in languages and "eng" in languages:
        return "fas+eng"
    if "fas" in languages:
        return "fas"
    if "eng" in languages:
        warnings.append("داده زبان فارسی Tesseract (fas) نصب نیست؛ OCR فقط با انگلیسی انجام شد.")
        return "eng"
    warnings.append("داده زبان فارسی/انگلیسی Tesseract پیدا نشد.")
    return None


def preprocess_for_ocr(image: Any) -> Any:
    """Grayscale + automatic contrast: Tesseract does better on clean, high-contrast pages."""
    from PIL import ImageOps

    return ImageOps.autocontrast(image.convert("L"), cutoff=1)


def _ocr_pil_image(image: Any, warnings: list[str], lang: str | None = None) -> str:
    lang = lang or _resolve_ocr_language(warnings)
    if not lang:
        return ""
    import pytesseract
    try:
        if OCR_PREPROCESS:
            image = preprocess_for_ocr(image)
        return pytesseract.image_to_string(image, lang=lang, config="--psm 6").strip()
    except Exception as exc:  # pragma: no cover - depends on local Tesseract install
        warnings.append(f"اجرای OCR ناموفق بود: {exc}")
        return ""


def _read_pdf_pages(path: Path, warnings: list[str]) -> list[str]:
    """Raw text of every page.

    pypdfium2 (PDFium) is the primary reader: on Persian PDFs it keeps word
    spacing and line structure, where pypdf often glues words together.
    pypdf is the fallback when pypdfium2 is missing or fails on a file.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None

    if pdfium is not None:
        try:
            document = pdfium.PdfDocument(str(path))
            try:
                pages = []
                for index in range(len(document)):
                    textpage = document[index].get_textpage()
                    try:
                        pages.append(textpage.get_text_range() or "")
                    finally:
                        textpage.close()
                return pages
            finally:
                document.close()
        except Exception as exc:
            warnings.append(f"خواندن PDF با pypdfium2 ناموفق بود؛ از pypdf استفاده شد: {exc}")

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ExtractionError(
            "برای خواندن PDF، بسته‌ها را نصب کن: python -m pip install -r requirements.txt"
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ExtractionError(f"باز کردن PDF ناموفق بود: {exc}") from exc

    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:
            pages.append("")
            warnings.append(f"استخراج متن صفحه {page_index} ناموفق بود: {exc}")
    return pages


class _PdfOcr:
    """Lazy, availability-aware OCR for individual PDF pages.

    Opens the PDF once, checks the OCR stack once (so a missing Tesseract is
    reported once, not once per page), and stops after OCR_MAX_PAGES so a
    scanned book cannot freeze the machine. PDF pages need Persian data (fas):
    English-only OCR of Persian text would produce plausible-looking garbage.
    """

    def __init__(self, path: Path, warnings: list[str]):
        self._path = path
        self._warnings = warnings
        self._document = None
        self._lang: str | None = None
        self._unavailable = False
        self.pages_done = 0
        self.limit_hit = False
        self._queue: list[int] = []
        self._futures: dict[int, Any] = {}
        self._executor: ThreadPoolExecutor | None = None
        self._workers = 1

    def enable_parallel(self, pages: list[int], workers: int) -> None:
        """OCR the given pages (in order) with ``workers`` threads.

        PDFium is not thread-safe, so pages are rendered one by one in the calling
        thread; only the Tesseract call runs in the pool. At most ``2 * workers``
        rendered pages are held in memory at once.
        """
        if workers > 1 and len(pages) > 1:
            self._queue = list(pages)
            self._workers = workers

    def _submit_window(self) -> None:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self._workers)
        while self._queue and len(self._futures) < self._workers * 2:
            index = self._queue.pop(0)
            if self.pages_done >= OCR_MAX_PAGES:
                self.limit_hit = True
                self._queue.clear()
                break
            try:
                image = self._document[index].render(scale=OCR_SCALE).to_pil()
            except Exception as exc:  # pragma: no cover - depends on the PDF
                self._warnings.append(f"تبدیل صفحه PDF برای OCR ناموفق بود: {exc}")
                continue
            self.pages_done += 1
            self._futures[index] = self._executor.submit(
                _ocr_pil_image, image, self._warnings, lang=self._lang
            )

    def _prepare(self) -> bool:
        try:
            import pypdfium2 as pdfium
        except ImportError:
            self._warnings.append("برای OCR صفحه‌های PDF، بسته pypdfium2 لازم است.")
            return False
        lang = _resolve_ocr_language(self._warnings)
        if not lang:
            return False
        if "fas" not in lang:
            self._warnings.append("OCR صفحه‌های PDF بدون داده زبان فارسی (fas) انجام نمی‌شود.")
            return False
        self._lang = lang
        self._document = pdfium.PdfDocument(str(self._path))
        return True

    def run(self, zero_based_page: int) -> str:
        if self._unavailable:
            return ""
        if OCR_MAX_PAGES <= 0:
            self._unavailable = True
            self._warnings.append("OCR غیرفعال است (ORGMIND_OCR_MAX_PAGES=0).")
            return ""
        # In parallel mode pages are counted when they are *submitted*, so a page that is
        # already in flight must still be returned even if the limit has just been reached.
        if self.pages_done >= OCR_MAX_PAGES and zero_based_page not in self._futures:
            self.limit_hit = True
            return ""
        if self._lang is None:
            try:
                ready = self._prepare()
            except Exception as exc:  # e.g. PDFium cannot open this particular file
                self._warnings.append(f"آماده‌سازی OCR برای این PDF ناموفق بود: {exc}")
                ready = False
            if not ready:
                self._unavailable = True
                return ""
        if self._queue or self._futures:
            self._submit_window()
            future = self._futures.pop(zero_based_page, None)
            if future is not None:
                try:
                    return future.result()
                except Exception as exc:  # pragma: no cover - depends on optional OCR stack
                    self._warnings.append(f"اجرای OCR ناموفق بود: {exc}")
                    return ""
        try:
            image = self._document[zero_based_page].render(scale=OCR_SCALE).to_pil()
            self.pages_done += 1
            return _ocr_pil_image(image, self._warnings, lang=self._lang)
        except Exception as exc:  # pragma: no cover - depends on optional OCR stack
            self._warnings.append(f"تبدیل صفحه PDF برای OCR ناموفق بود: {exc}")
            return ""

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if self._document is not None:
            self._document.close()
            self._document = None


def _extract_pdf(path: Path, warnings: list[str], progress=None) -> list[dict[str, Any]]:
    """One unit per page. Garbled/empty pages are retried with OCR.

    Every unit carries a ``quality`` field ('ok', 'suspect', 'garbled', 'empty');
    ingestion uses it to decide what may be indexed (see orgmind.quality).
    """
    raw_pages = _read_pdf_pages(path, warnings)
    ocr = _PdfOcr(path, warnings)
    units: list[dict[str, Any]] = []

    try:
        if OCR_WORKERS > 1:
            needs_ocr = [
                i for i, raw in enumerate(raw_pages)
                if classify_page(raw) == "garbled"
                or classify_page(repair_extracted_text(raw)) in ("empty", "garbled", "short")
            ]
            ocr.enable_parallel(needs_ocr, OCR_WORKERS)
        for page_number, raw in enumerate(raw_pages, start=1):
            # Judge garbledness on the RAW text: repairing strips the control
            # characters, which would hide how broken the page really was.
            raw_quality = classify_page(raw)
            text = repair_extracted_text(raw)
            quality = "garbled" if raw_quality == "garbled" else classify_page(text)
            method = "pdf_text"

            if quality in ("empty", "garbled", "short"):
                ocr_text = repair_extracted_text(ocr.run(page_number - 1))
                ocr_quality = classify_page(ocr_text)
                if ocr_quality in ("ok", "suspect") and len(ocr_text) > len(text):
                    text, quality, method = ocr_text, ocr_quality, "ocr"

            units.append({
                "page_number": page_number,
                "section_label": None,
                "text": text if quality != "empty" else "",
                "extraction_method": method,
                "quality": quality,
            })
            if progress is not None:
                progress("extract", page_number, len(raw_pages))
    finally:
        ocr.close()

    if ocr.limit_hit:
        warnings.append(
            f"OCR پس از {OCR_MAX_PAGES} صفحه متوقف شد (سقف ORGMIND_OCR_MAX_PAGES)؛ "
            "صفحه‌های باقی‌مانده ثبت نشدند."
        )
    return units


def _extract_docx(path: Path) -> list[dict[str, Any]]:
    try:
        from docx import Document
    except ImportError as exc:
        raise ExtractionError("برای خواندن Word، نصب کن: python -m pip install python-docx") from exc

    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"باز کردن فایل Word ناموفق بود: {exc}") from exc

    sections: list[dict[str, Any]] = []
    current_heading = "متن اصلی سند"
    current_lines: list[str] = []

    def flush() -> None:
        if current_lines:
            sections.append({
                "page_number": None,
                "section_label": current_heading,
                "text": "\n".join(current_lines),
                "extraction_method": "docx_text",
            })

    for block in doc.iter_inner_content():
        # Paragraph and Table are returned by python-docx's iter_inner_content.
        if hasattr(block, "style") and hasattr(block, "text"):
            paragraph_text = (block.text or "").strip()
            if not paragraph_text:
                continue
            style_name = getattr(getattr(block, "style", None), "name", "") or ""
            if style_name.lower().startswith("heading"):
                flush()
                current_lines = []
                current_heading = paragraph_text
            else:
                current_lines.append(paragraph_text)
        elif hasattr(block, "rows"):
            for row in block.rows:
                values = [cell.text.strip().replace("\n", " / ") for cell in row.cells]
                if any(values):
                    current_lines.append(" | ".join(values))
    flush()
    if not sections:
        sections.append({"page_number": None, "section_label": current_heading,
                         "text": "", "extraction_method": "docx_text"})
    return sections


def _extract_excel(path: Path) -> list[dict[str, Any]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ExtractionError("برای خواندن Excel، نصب کن: python -m pip install openpyxl") from exc

    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception as exc:
        raise ExtractionError(f"باز کردن فایل Excel ناموفق بود: {exc}") from exc

    units: list[dict[str, Any]] = []
    for sheet in workbook.worksheets:
        lines: list[str] = []
        for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
            cells = [str(value).strip() for value in row if value is not None and str(value).strip()]
            if cells:
                lines.append(f"ردیف {row_number}: " + " | ".join(cells))
        if lines:
            units.append({
                "page_number": None,
                "section_label": f"برگه: {sheet.title}",
                "text": "\n".join(lines),
                "extraction_method": "xlsx_text",
            })
    workbook.close()
    return units


def _extract_csv(path: Path) -> list[dict[str, Any]]:
    text = ""
    for encoding in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as file:
                rows = list(csv.reader(file))
            text = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows if any(cell.strip() for cell in row))
            break
        except UnicodeDecodeError:
            continue
    if not text:
        raise ExtractionError("خواندن CSV ناموفق بود یا فایل خالی است.")
    return [{"page_number": None, "section_label": "جدول CSV", "text": text,
             "extraction_method": "csv_text"}]


def _extract_text(path: Path) -> list[dict[str, Any]]:
    raw = None
    for encoding in ("utf-8-sig", "cp1256", "utf-16"):
        try:
            raw = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise ExtractionError("رمزگذاری فایل متنی شناسایی نشد؛ لطفاً فایل را با UTF-8 ذخیره کن.")
    return [{"page_number": None, "section_label": "متن سند", "text": raw,
             "extraction_method": "plain_text"}]


def _extract_image(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ExtractionError("برای خواندن تصویر، Pillow را نصب کن: python -m pip install Pillow") from exc
    try:
        with Image.open(path) as image:
            text = _ocr_pil_image(image, warnings)
    except Exception as exc:
        raise ExtractionError(f"باز کردن تصویر ناموفق بود: {exc}") from exc
    if not text:
        warnings.append("از تصویر متنی استخراج نشد؛ تنظیم OCR و بسته زبان فارسی را بررسی کن.")
        return []
    return [{"page_number": 1, "section_label": "تصویر / OCR", "text": text,
             "extraction_method": "ocr"}]


def extract_file(
    file_path: str | Path, progress=None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract units from a file. ``progress(stage, done, total)`` is called per PDF page."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ExtractionError("فایل ورودی پیدا نشد.")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(f"این فرمت فعلاً پشتیبانی نمی‌شود: {suffix or 'بدون پسوند'}")

    warnings: list[str] = []
    if suffix == ".pdf":
        units = _extract_pdf(path, warnings, progress)
    elif suffix == ".docx":
        units = _extract_docx(path)
    elif suffix in {".xlsx", ".xlsm"}:
        units = _extract_excel(path)
    elif suffix == ".csv":
        units = _extract_csv(path)
    elif suffix in {".txt", ".md"}:
        units = _extract_text(path)
    else:
        units = _extract_image(path, warnings)

    if not any((unit.get("text") or "").strip() for unit in units):
        warnings.append("هیچ متن قابل جست‌وجویی از این فایل استخراج نشد.")
    # The same message must never be repeated once per page.
    return units, list(dict.fromkeys(warnings))
