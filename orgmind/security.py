"""Upload validation: trust file contents, not the file extension."""
from __future__ import annotations

import zipfile
from pathlib import Path

MAX_ZIP_ENTRIES = 5000
MAX_UNCOMPRESSED_BYTES = 300 * 1024 * 1024   # sum of all entries in a DOCX/XLSX
MAX_COMPRESSION_RATIO = 200                    # per entry; zip-bomb guard

_IMAGE_SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".bmp": (b"BM",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}
_ZIP_MARKERS = {
    ".docx": "word/document.xml",
    ".xlsx": "xl/workbook.xml",
    ".xlsm": "xl/workbook.xml",
}
_TEXT_BOMS = (b"\xff\xfe", b"\xfe\xff", b"\xef\xbb\xbf")


class UploadValidationError(ValueError):
    """The file content does not match its extension or looks dangerous."""


def validate_upload(path: str | Path) -> None:
    """Raise UploadValidationError (Persian message) if the file is not what it claims."""
    path = Path(path)
    suffix = path.suffix.lower()
    with path.open("rb") as handle:
        head = handle.read(4096)

    if not head:
        raise UploadValidationError("فایل خالی است.")

    if suffix == ".pdf":
        if b"%PDF-" not in head[:1024]:
            raise UploadValidationError("این فایل با پسوند PDF، PDF واقعی نیست.")
    elif suffix in _ZIP_MARKERS:
        _validate_office_zip(path, _ZIP_MARKERS[suffix], suffix)
    elif suffix in _IMAGE_SIGNATURES:
        if not head.startswith(_IMAGE_SIGNATURES[suffix]):
            raise UploadValidationError(f"محتوای فایل با پسوند {suffix} هم‌خوان نیست.")
    elif suffix == ".webp":
        if not (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
            raise UploadValidationError("محتوای فایل با پسوند webp هم‌خوان نیست.")
    elif suffix in {".txt", ".md", ".csv"}:
        if not head.startswith(_TEXT_BOMS) and b"\x00" in head:
            raise UploadValidationError("این فایل متنی نیست (بایت‌های باینری دارد).")


def _validate_office_zip(path: Path, marker: str, suffix: str) -> None:
    if not zipfile.is_zipfile(path):
        raise UploadValidationError(f"این فایل با پسوند {suffix}، فایل Office معتبر نیست.")
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise UploadValidationError("ساختار فایل مشکوک است (تعداد اجزای داخلی بسیار زیاد).")
            if marker not in {info.filename for info in infos}:
                raise UploadValidationError(f"این فایل با پسوند {suffix}، فایل Office معتبر نیست.")
            total = 0
            for info in infos:
                total += info.file_size
                if info.compress_size and info.file_size / info.compress_size > MAX_COMPRESSION_RATIO \
                        and info.file_size > 10 * 1024 * 1024:
                    raise UploadValidationError("فایل فشرده‌سازی مشکوک دارد (احتمال zip bomb).")
            if total > MAX_UNCOMPRESSED_BYTES:
                raise UploadValidationError("حجم محتوای باز‌شدهٔ فایل بیش از حد مجاز است.")
    except zipfile.BadZipFile as exc:
        raise UploadValidationError(f"فایل Office خراب است: {exc}") from exc
