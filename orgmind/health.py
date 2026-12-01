"""Self-checks for the things that usually go wrong on a new machine."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import DATA_DIR, DB_PATH, STORAGE_DIR
from .database import database_connection, initialize_database

LOW_DISK_BYTES = 500 * 1024 * 1024
_CLOUD_FOLDERS = {
    "onedrive": "OneDrive", "dropbox": "Dropbox", "google drive": "Google Drive", "googledrive": "Google Drive",
    "icloud": "iCloud", "yandex.disk": "Yandex Disk", "mega": "MEGA",
}


def cloud_sync_provider(path: str | Path) -> str | None:
    """Name of the cloud-sync service if ``path`` lies inside its folder (e.g. OneDrive).

    SQLite keeps `-wal` / `-shm` side files that sync clients lock or upload half-written,
    which causes «database is locked» errors and can corrupt the database.
    """
    parts = [p.lower() for p in str(path).replace("\\", "/").split("/")]
    for part in parts:
        for marker, name in _CLOUD_FOLDERS.items():
            if part == marker or part.startswith(marker + " -") or part.startswith(marker + " ("):
                return name
    return None


def _check(name: str, ok: bool | None, detail: str) -> dict[str, Any]:
    """ok=True fine, False broken, None = optional feature that is simply off."""
    return {"name": name, "ok": ok, "detail": detail}


def _model_installed(wanted: str, installed: list[str]) -> bool:
    return wanted in installed or f"{wanted}:latest" in installed or (
        ":" not in wanted and any(name.split(":")[0] == wanted for name in installed)
    )


def check_ollama(timeout: float = 5.0) -> list[dict[str, Any]]:
    from . import embeddings
    from .llm import get_base_url, get_model

    url = get_base_url() + "/api/tags"
    try:
        with urlopen(Request(url), timeout=timeout) as response:
            installed = [m.get("name", "") for m in json.loads(response.read().decode("utf-8")).get("models", [])]
    except HTTPError as error:
        return [_check("Ollama", False, f"پاسخ HTTP {error.code} از {url}")]
    except (URLError, TimeoutError, ValueError, OSError):
        return [_check("Ollama", False, f"به {get_base_url()} وصل نشد؛ Ollama را اجرا کن (ollama serve).")]
    checks = [_check("Ollama", True, f"در دسترس است ({len(installed)} مدل نصب‌شده)")]
    model = get_model()
    checks.append(
        _check("مدل زبانی", True, f"«{model}» نصب است")
        if _model_installed(model, installed)
        else _check("مدل زبانی", False, f"«{model}» نصب نیست؛ اجرا کن: ollama pull {model}")
    )
    if embeddings.is_enabled():
        embed = embeddings.get_embed_model()
        checks.append(
            _check("مدل embedding", True, f"«{embed}» نصب است")
            if _model_installed(embed, installed)
            else _check("مدل embedding", False, f"«{embed}» نصب نیست؛ اجرا کن: ollama pull {embed}")
        )
    else:
        checks.append(_check("مدل embedding", None, "خاموش (ORGMIND_EMBED_MODEL تنظیم نشده)"))
    return checks


def check_tesseract() -> dict[str, Any]:
    command = os.getenv("TESSERACT_CMD") or "tesseract"
    if not (shutil.which(command) or Path(command).is_file()):
        return _check("OCR (Tesseract)", None, "نصب نیست؛ فقط PDFهای دارای متن خوانده می‌شوند.")
    try:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = command
        languages = set(pytesseract.get_languages(config=""))
    except ImportError:
        return _check("OCR (Tesseract)", None, "Tesseract هست ولی بسته‌های Python (requirements-ocr.txt) نصب نیستند.")
    except Exception as exc:
        return _check("OCR (Tesseract)", False, f"اجرای Tesseract ناموفق بود: {exc}")
    if "fas" not in languages:
        return _check("OCR (Tesseract)", False, "داده زبان فارسی (fas) نصب نیست؛ OCR فارسی کار نمی‌کند.")
    return _check("OCR (Tesseract)", True, "Tesseract با زبان فارسی آماده است")


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def check_storage(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    path = Path(db_path or DB_PATH)
    initialize_database(path)
    with database_connection(path) as connection:
        counts = {
            table: connection.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
            for table in ("organizations", "documents", "chunks", "chunk_embeddings")
        }
    mb = lambda n: f"{n / 1024 / 1024:.1f} مگابایت"  # noqa: E731
    checks = [_check("پایگاه داده", True,
                     f"{mb(path.stat().st_size)} — {counts['organizations']} سازمان، "
                     f"{counts['documents']} سند، {counts['chunks']} بخش، {counts['chunk_embeddings']} بردار")]
    storage = Path(STORAGE_DIR) if db_path is None else path.parent / "storage"
    checks.append(_check("فایل‌های اصلی", True, mb(_dir_size(storage))))
    provider = cloud_sync_provider(path.resolve())
    if provider:
        checks.append(_check(
            "محل داده", False,
            f"پوشهٔ داده داخل {provider} است و همگام‌سازی می‌تواند پایگاه داده را قفل یا خراب کند. "
            "داده را به مسیری بیرون از آن ببر و در .env بنویس: ORGMIND_DATA_DIR=C:\\orgmind_data"))
    try:
        free = shutil.disk_usage(path.parent).free
        checks.append(_check("فضای دیسک", free > LOW_DISK_BYTES, f"{mb(free)} آزاد"
                             + ("" if free > LOW_DISK_BYTES else " — کم است"))) 
    except OSError:
        pass
    return checks


def check_telegram(db_path: str | Path | None = None) -> dict[str, Any]:
    """Is the bot configured, and is it running (its heartbeat is fresh)? No network call."""
    if not os.getenv("TELEGRAM_BOT_TOKEN", "").strip():
        return _check("ربات تلگرام", None, "توکن تنظیم نشده (اختیاری؛ از پنل مدیریت یا فایل .env)")
    from .telegram_links import bot_status

    status = bot_status(db_path)
    if status["running"]:
        return _check("ربات تلگرام", True, "روشن است" + (f" (@{status['username']})" if status["username"] else ""))
    return _check("ربات تلگرام", False, "توکن تنظیم شده ولی ربات اجرا نیست؛ bot.bat را اجرا کن")


def run_health_checks(db_path: str | Path | None = None, *, include_ollama: bool = True) -> list[dict[str, Any]]:
    checks = list(check_ollama()) if include_ollama else []
    checks.append(check_tesseract())
    checks += check_storage(db_path)
    checks.append(check_telegram(db_path))
    return checks
