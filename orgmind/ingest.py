
from __future__ import annotations

import hashlib
import shutil
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .chunker import chunk_units
from .cleaning import strip_repeated_lines
from .config import DATA_DIR, MAX_UPLOAD_BYTES, STORAGE_DIR
from .database import (
    find_document_by_hash,
    get_organization,
    get_document,
    insert_document,
    update_document_metadata,
)
from .extractors import extract_file
from .quality import assess_units, describe_report
from .security import validate_upload


def _sha256(path: Path) -> str:
    """Calculate SHA256 hash of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def _quality_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Small, serializable view of a quality report."""
    return {
        "verdict": report["verdict"],
        "reason": report.get("reason"),
        "total_pages": report["total"],
        "unreadable_pages": len(report["bad_pages"]),
        "suspect_pages": len(report["suspect_pages"]),
    }


def ingest_file(
    organization_id: str,
    file_path: str | Path,
    *,
    title: str | None = None,
    original_filename: str | None = None,
    db_path: str | Path | None = None,
    storage_dir: str | Path | None = None,
    legal_status: str = "active",
    approved_at: str | None = None,
    doc_number: str | None = None,
    notes: str | None = None,
    progress_callback=None,
    replaces_document_id: str | None = None,
) -> dict[str, Any]:
    """
    Extract, chunk, store, and index a source file
    for one organization.

    The original uploaded filename is preserved separately
    from the temporary file path.
    """

    # --------------------------------------------------
    # 1. VALIDATE SOURCE FILE
    # --------------------------------------------------

    source = Path(file_path).resolve()

    if not source.exists() or not source.is_file():
        raise FileNotFoundError(
            "فایل ورودی پیدا نشد."
        )

    if source.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError(
            "حجم فایل از سقف ۳۰ مگابایت نسخه اولیه بیشتر است."
        )

    # Trust the content, not the extension (also blocks zip bombs).
    validate_upload(source)

    # A new version of an existing document: the old one becomes «superseded» only
    # after the new one is safely indexed.
    previous = None
    if replaces_document_id:
        previous = get_document(organization_id, replaces_document_id, db_path)
        if previous is None:
            raise ValueError("سند قبلی برای جایگزینی پیدا نشد.")

    # --------------------------------------------------
    # 2. PRESERVE ORIGINAL FILENAME
    # --------------------------------------------------

    raw_filename = str(
        original_filename or source.name
    )

    # Normalize separators and retain only the filename.
    display_filename = Path(
        raw_filename.replace("\\", "/")
    ).name

    if not display_filename:
        display_filename = source.name

    # --------------------------------------------------
    # 3. VALIDATE ORGANIZATION
    # --------------------------------------------------

    organization = get_organization(
        organization_id,
        db_path
    )

    if not organization:
        raise ValueError(
            "سازمان انتخاب‌شده در پایگاه داده پیدا نشد."
        )

    # --------------------------------------------------
    # 4. CALCULATE HASH AND CHECK DUPLICATES
    # --------------------------------------------------

    digest = _sha256(source)

    duplicate = find_document_by_hash(
        organization_id,
        digest,
        db_path
    )

    if duplicate:
        return {
            "status": "duplicate",
            "document": duplicate,
            "warnings": [
                "این فایل قبلاً برای همین سازمان ثبت شده است."
            ],
        }

    # --------------------------------------------------
    # 5. EXTRACT DOCUMENT CONTENT
    # --------------------------------------------------

    if progress_callback is not None:
        units, warnings = extract_file(source, progress=progress_callback)
    else:
        units, warnings = extract_file(source)

    # --------------------------------------------------
    # 5b. QUALITY GATE
    #
    # Never index text that is not real text (control characters,
    # a watermark repeated on every page, ...). Unreadable pages are
    # skipped and reported; a fully unreadable file is refused.
    # --------------------------------------------------

    report = assess_units(units)
    warnings = warnings + describe_report(report)

    if report["verdict"] == "unreadable" and report.get("reason") != "no_text":
        return {
            "status": "poor_quality",
            "document": None,
            "warnings": warnings,
            "quality": _quality_summary(report),
        }

    units = report["good_units"]

    # Running headers / footers / page numbers / repeated watermarks are noise.
    if any("quality" in unit for unit in units):
        units, removed_lines = strip_repeated_lines(units)
        if removed_lines:
            examples = "؛ ".join(f"«{line[:40]}»" for line, _ in removed_lines[:3])
            warnings = warnings + [
                f"{len(removed_lines)} خط تکراری (سرصفحه، پاصفحه یا واترمارک) از متن حذف شد: {examples}"
            ]

    # --------------------------------------------------
    # 6. CHUNK DOCUMENT CONTENT
    # --------------------------------------------------

    chunks = chunk_units(units)

    if not chunks:
        return {
            "status": "no_text",
            "document": None,
            "warnings": warnings,
        }

    # --------------------------------------------------
    # 7. CREATE DOCUMENT ID
    # --------------------------------------------------

    document_id = str(uuid.uuid4())

    # --------------------------------------------------
    # 8. PREPARE ORGANIZATION STORAGE
    # --------------------------------------------------

    target_root = Path(
        storage_dir or STORAGE_DIR or (DATA_DIR / "storage")
    )

    organization_dir = target_root / organization_id

    organization_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # The stored file uses a UUID, not the original filename.
    stored_file = organization_dir / (
        f"{document_id}{source.suffix.lower()}"
    )

    # --------------------------------------------------
    # 9. COPY FILE TO PERMANENT STORAGE
    # --------------------------------------------------

    shutil.copy2(
        source,
        stored_file
    )

    # --------------------------------------------------
    # 10. PREPARE DOCUMENT METADATA
    # --------------------------------------------------

    document_title = (
        title or Path(display_filename).stem
    ).strip()

    if not document_title:
        document_title = Path(display_filename).stem

    document = {
        "id": document_id,
        "organization_id": organization_id,

        "title": document_title,

        # Preserve the real uploaded filename.
        "original_filename": display_filename,

        # Internal storage path remains UUID-based.
        "stored_path": str(stored_file),

        "file_extension": source.suffix.lower(),

        "sha256": digest,

        "status": "partial" if report["verdict"] == "partial" else "indexed",

        "version": (previous["version"] + 1) if previous else 1,
        "replaces_id": previous["id"] if previous else None,

        "legal_status": legal_status,
        "approved_at": approved_at,
        "doc_number": doc_number,
        "notes": notes,

        "uploaded_at": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
    }

    # --------------------------------------------------
    # 11. INSERT DOCUMENT AND CHUNKS INTO DATABASE
    # --------------------------------------------------

    try:

        insert_document(
            document,
            chunks,
            db_path
        )

    except Exception:

        # Remove copied file if database insertion fails.
        stored_file.unlink(
            missing_ok=True
        )

        raise

    if previous:
        update_document_metadata(
            organization_id, previous["id"], legal_status="superseded", db_path=db_path
        )

    # --------------------------------------------------
    # 11b. OPTIONAL SEMANTIC INDEX (never blocks ingestion)
    # --------------------------------------------------

    from . import embeddings

    if embeddings.is_enabled():
        try:
            embeddings.embed_pending(organization_id, db_path)
        except Exception as exc:
            warnings = warnings + [
                f"سند ثبت شد اما بردارهای معنایی ساخته نشد ({exc}). بعداً "
                "scripts/embed_index.py را اجرا کن."
            ]

    # --------------------------------------------------
    # 12. RETURN INGESTION RESULT
    # --------------------------------------------------

    return {
        "status": "indexed",

        "document": document,

        "chunk_count": len(chunks),

        "unit_count": len(units),

        "warnings": warnings,

        "quality": _quality_summary(report),

        "replaced_document_id": previous["id"] if previous else None,
    }
