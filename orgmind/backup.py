"""Consistent backups of the whole knowledge base (database + original files)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from . import __version__
from .config import DATA_DIR

DB_NAME = "orgmind.db"
MANIFEST = "manifest.json"


class BackupError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def create_backup(destination_dir: str | Path, data_dir: str | Path | None = None) -> Path:
    """Write ``orgmind-backup-<time>.zip``. Uses SQLite's online backup API, so the
    database can be in use (WAL mode) while it is copied."""
    data = Path(data_dir or DATA_DIR)
    source_db = data / DB_NAME
    if not source_db.is_file():
        raise BackupError(f"پایگاه داده‌ای در {data} پیدا نشد.")
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    target = destination / f"orgmind-backup-{stamp}.zip"

    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / DB_NAME
        source = sqlite3.connect(source_db)
        copy = sqlite3.connect(snapshot)
        try:
            source.backup(copy)
            counts = {t: copy.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in ("organizations", "documents", "chunks")}
        finally:
            copy.close()
            source.close()
        files = [f for f in (data / "storage").rglob("*") if f.is_file()] if (data / "storage").exists() else []
        manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "orgmind_version": __version__, "db_sha256": _sha256(snapshot),
            "stored_files": len(files), **counts,
        }
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(snapshot, DB_NAME)
            for file in files:
                archive.write(file, str(PurePosixPath("storage", *file.relative_to(data / "storage").parts)))
            archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    return target


def _safe_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    for info in archive.infolist():
        name = PurePosixPath(info.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or (name.parts and ":" in name.parts[0]):
            raise BackupError(f"مسیر ناامن در فایل پشتیبان: {info.filename}")
        members.append(info)
    return members


def verify_backup(zip_path: str | Path) -> dict[str, Any]:
    """Check a backup without restoring it; returns its manifest."""
    path = Path(zip_path)
    try:
        with zipfile.ZipFile(path) as archive:
            _safe_members(archive)
            if archive.testzip() is not None:
                raise BackupError("فایل zip آسیب دیده است.")
            names = set(archive.namelist())
            if MANIFEST not in names or DB_NAME not in names:
                raise BackupError("این فایل، پشتیبان OrgMind نیست.")
            manifest = json.loads(archive.read(MANIFEST).decode("utf-8"))
            with tempfile.TemporaryDirectory() as tmp:
                archive.extract(DB_NAME, tmp)
                restored = Path(tmp) / DB_NAME
                if _sha256(restored) != manifest.get("db_sha256"):
                    raise BackupError("هش پایگاه داده با مانیفست یکی نیست.")
                connection = sqlite3.connect(restored)
                try:
                    if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise BackupError("بررسی یکپارچگی پایگاه داده ناموفق بود.")
                finally:
                    connection.close()
    except zipfile.BadZipFile as exc:
        raise BackupError(f"فایل zip معتبر نیست: {exc}") from exc
    return manifest


def restore_backup(zip_path: str | Path, data_dir: str | Path | None = None, *, force: bool = False) -> dict[str, Any]:
    """Restore a backup into ``data_dir``. An existing database is refused unless
    ``force`` is true; then it is moved aside, never deleted."""
    manifest = verify_backup(zip_path)
    data = Path(data_dir or DATA_DIR)
    data.mkdir(parents=True, exist_ok=True)
    existing = [p for p in (data / DB_NAME, data / "storage") if p.exists()]
    if existing and not force:
        raise FileExistsError(f"در {data} داده وجود دارد؛ برای جایگزینی از force استفاده کن (نسخهٔ قبلی کنار گذاشته می‌شود).")
    if existing:
        aside = data / f"before-restore-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        aside.mkdir()
        for item in existing:
            shutil.move(str(item), str(aside / item.name))
        for sidecar in (data / f"{DB_NAME}-wal", data / f"{DB_NAME}-shm"):
            if sidecar.exists():
                shutil.move(str(sidecar), str(aside / sidecar.name))
    with zipfile.ZipFile(zip_path) as archive:
        for info in _safe_members(archive):
            if info.filename != MANIFEST:
                archive.extract(info, data)
    return manifest
