import io
import json
import os
import sqlite3
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from orgmind import audit, backup, cache, health
from orgmind.database import (
    create_organization, database_connection, initialize_database, insert_document, update_document_metadata,
)


def _doc(org, doc_id, **extra):
    base = {"id": doc_id, "organization_id": org, "title": f"سند {doc_id}",
            "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
            "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1}
    base.update(extra)
    return base


def _chunk(i, text):
    return {"chunk_index": i, "page_number": 1, "section_label": None, "content": text, "extraction_method": "text"}


ANSWER = {"status": "answered", "answer": "۲۴ روز [S1]", "sources": [{"source_id": "S1"}], "confidence": "high"}


class CacheTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [_chunk(0, "مرخصی")], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_miss_then_hit(self):
        self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است؟", db_path=self.db))
        self.assertTrue(cache.put_cached(self.org, "مرخصی چند روز است؟", ANSWER, db_path=self.db))
        hit = cache.get_cached(self.org, "مرخصی چند روز است؟", db_path=self.db)
        self.assertEqual(hit["result"], ANSWER)
        self.assertEqual(hit["hits"], 1)
        self.assertEqual(cache.get_cached(self.org, "مرخصی چند روز است؟", db_path=self.db)["hits"], 2)

    def test_punctuation_digits_and_letter_variants_share_one_entry(self):
        cache.put_cached(self.org, "مرخصی ۲۴ روز  است؟", ANSWER, db_path=self.db)
        self.assertIsNotNone(cache.get_cached(self.org, "مرخصی 24 روز است", db_path=self.db))
        self.assertIsNotNone(cache.get_cached(self.org, "مرخصي 24 روز است!", db_path=self.db))

    def test_include_inactive_has_its_own_entry(self):
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, False, self.db)
        self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است", True, self.db))

    def test_only_successful_answers_are_stored(self):
        for status in ("no_evidence", "ai_error", "invalid_question"):
            self.assertFalse(cache.put_cached(self.org, "سؤال", {"status": status}, db_path=self.db))
        self.assertEqual(cache.cache_stats(self.org, self.db)["entries"], 0)

    def test_changing_the_documents_invalidates_the_cache(self):
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, db_path=self.db)
        insert_document(_doc(self.org, "d2"), [_chunk(0, "تازه")], self.db)                # upload
        self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است", db_path=self.db))
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, db_path=self.db)
        update_document_metadata(self.org, "d1", legal_status="repealed", db_path=self.db)   # legal status
        self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است", db_path=self.db))

    def test_changing_the_model_invalidates_the_cache(self):
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, db_path=self.db)
        with patch.dict(os.environ, {"OLLAMA_MODEL": "another-model"}):
            self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است", db_path=self.db))

    def test_old_entries_expire(self):
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, db_path=self.db)
        old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat(timespec="seconds")
        with database_connection(self.db) as con:
            con.execute("UPDATE answer_cache SET created_at = ?", (old,))
        self.assertIsNone(cache.get_cached(self.org, "مرخصی چند روز است", db_path=self.db))

    def test_ttl_zero_disables_the_cache(self):
        with patch.dict(os.environ, {"ORGMIND_CACHE_TTL_HOURS": "0"}):
            self.assertFalse(cache.is_enabled())
            self.assertFalse(cache.put_cached(self.org, "سؤال", ANSWER, db_path=self.db))
            self.assertIsNone(cache.get_cached(self.org, "سؤال", db_path=self.db))

    def test_organizations_do_not_share_answers(self):
        other = create_organization("دیگر", db_path=self.db)
        cache.put_cached(self.org, "مرخصی چند روز است", ANSWER, db_path=self.db)
        self.assertIsNone(cache.get_cached(other, "مرخصی چند روز است", db_path=self.db))

    def test_clear_and_stats(self):
        cache.put_cached(self.org, "یک سؤال کامل", ANSWER, db_path=self.db)
        cache.put_cached(self.org, "سؤال دوم کامل", ANSWER, db_path=self.db)
        self.assertEqual(cache.cache_stats(self.org, self.db)["entries"], 2)
        self.assertEqual(cache.clear_cache(self.org, self.db), 2)
        self.assertEqual(cache.cache_stats(self.org, self.db)["entries"], 0)

    def test_entries_per_organization_are_capped(self):
        with patch.object(cache, "MAX_ENTRIES_PER_ORG", 3):
            for i in range(6):
                cache.put_cached(self.org, f"سؤال شماره {i} کامل", ANSWER, db_path=self.db)
        self.assertEqual(cache.cache_stats(self.org, self.db)["entries"], 3)


class RateLimitTests(unittest.TestCase):

    def test_recent_events_are_counted_per_user_and_window(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.db"
            for _ in range(3):
                audit.log_event("ask", username="sara", db_path=db)
            audit.log_event("ask", username="ali", db_path=db)
            audit.log_event("upload", username="sara", db_path=db)
            self.assertEqual(audit.count_recent_events("ask", "sara", 60, db), 3)
            self.assertEqual(audit.count_recent_events("ask", "ali", 60, db), 1)
            self.assertEqual(audit.count_recent_events("ask", "nobody", 60, db), 0)
            old = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(timespec="seconds")
            with database_connection(db) as con:
                con.execute("UPDATE audit_log SET ts = ?", (old,))
            self.assertEqual(audit.count_recent_events("ask", "sara", 60, db), 0)


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class HealthTests(unittest.TestCase):

    def test_ollama_down(self):
        with patch("orgmind.health.urlopen", side_effect=URLError("refused")):
            checks = health.check_ollama()
        self.assertEqual(len(checks), 1)
        self.assertFalse(checks[0]["ok"])
        self.assertIn("ollama serve", checks[0]["detail"])

    def test_model_installed_and_missing(self):
        tags = {"models": [{"name": "qwen3.5:4b"}, {"name": "bge-m3:latest"}]}
        with patch("orgmind.health.urlopen", return_value=_Resp(tags)), patch.dict(os.environ, {"OLLAMA_MODEL": "qwen3.5:4b", "ORGMIND_EMBED_MODEL": ""}):
            checks = {c["name"]: c for c in health.check_ollama()}
        self.assertTrue(checks["Ollama"]["ok"])
        self.assertTrue(checks["مدل زبانی"]["ok"])
        self.assertIsNone(checks["مدل embedding"]["ok"])
        with patch("orgmind.health.urlopen", return_value=_Resp(tags)), patch.dict(os.environ, {"OLLAMA_MODEL": "llama3", "ORGMIND_EMBED_MODEL": "bge-m3"}):
            checks = {c["name"]: c for c in health.check_ollama()}
        self.assertFalse(checks["مدل زبانی"]["ok"])
        self.assertIn("ollama pull llama3", checks["مدل زبانی"]["detail"])
        self.assertTrue(checks["مدل embedding"]["ok"])           # «bge-m3» matches «bge-m3:latest»

    def test_tesseract_missing_is_optional_not_an_error(self):
        with patch("orgmind.health.shutil.which", return_value=None), patch.dict(os.environ, {"TESSERACT_CMD": ""}):
            check = health.check_tesseract()
        self.assertIsNone(check["ok"])

    def test_storage_report_counts_rows(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "t.db"
            initialize_database(db)
            org = create_organization("سازمان", db_path=db)
            insert_document(_doc(org, "d1"), [_chunk(0, "الف"), _chunk(1, "ب")], db)
            checks = {c["name"]: c for c in health.check_storage(db)}
        self.assertTrue(checks["پایگاه داده"]["ok"])
        self.assertIn("1 سند", checks["پایگاه داده"]["detail"])
        self.assertIn("2 بخش", checks["پایگاه داده"]["detail"])

    def test_cloud_sync_folders_are_recognized(self):
        self.assertEqual(health.cloud_sync_provider(r"C:\Users\zahed\OneDrive\Desktop\01\OrgMind"), "OneDrive")
        self.assertEqual(health.cloud_sync_provider(r"C:\Users\a\OneDrive - Contoso\x"), "OneDrive")
        self.assertEqual(health.cloud_sync_provider("/home/u/Dropbox/work"), "Dropbox")
        self.assertEqual(health.cloud_sync_provider("/home/u/Google Drive/x"), "Google Drive")
        self.assertIsNone(health.cloud_sync_provider(r"C:\orgmind_data"))
        self.assertIsNone(health.cloud_sync_provider("/home/u/projects/onedrive-notes"))    # only real sync folders

    def test_storage_check_fails_inside_a_cloud_folder(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "OneDrive" / "data" / "t.db"
            db.parent.mkdir(parents=True)
            checks = {c["name"]: c for c in health.check_storage(db)}
        self.assertFalse(checks["محل داده"]["ok"])
        self.assertIn("ORGMIND_DATA_DIR", checks["محل داده"]["detail"])

    def test_run_all_checks_returns_every_section(self):
        with TemporaryDirectory() as tmp:
            names = [c["name"] for c in health.run_health_checks(Path(tmp) / "t.db", include_ollama=False)]
        self.assertIn("OCR (Tesseract)", names)
        self.assertIn("پایگاه داده", names)


class BackupTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data = self.root / "data"
        (self.data / "storage" / "org1").mkdir(parents=True)
        (self.data / "storage" / "org1" / "a.txt").write_text("فایل اصلی", encoding="utf-8")
        db = self.data / "orgmind.db"
        self.org = create_organization("سازمان", db_path=db)
        insert_document(_doc(self.org, "d1"), [_chunk(0, "مرخصی استحقاقی")], db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_verify_restore_round_trip(self):
        archive = backup.create_backup(self.root / "out", self.data)
        manifest = backup.verify_backup(archive)
        self.assertEqual((manifest["organizations"], manifest["documents"], manifest["chunks"], manifest["stored_files"]), (1, 1, 1, 1))
        target = self.root / "restored"
        backup.restore_backup(archive, target)
        from orgmind.database import search_chunks
        self.assertEqual(len(search_chunks(self.org, "مرخصی", db_path=target / "orgmind.db")), 1)
        self.assertEqual((target / "storage" / "org1" / "a.txt").read_text(encoding="utf-8"), "فایل اصلی")

    def test_backup_works_while_the_database_is_open_and_in_wal_mode(self):
        keeper = sqlite3.connect(self.data / "orgmind.db")
        keeper.execute("SELECT 1 FROM documents").fetchall()
        try:
            archive = backup.create_backup(self.root / "out", self.data)
        finally:
            keeper.close()
        self.assertEqual(backup.verify_backup(archive)["documents"], 1)

    def test_restore_refuses_to_overwrite_without_force(self):
        archive = backup.create_backup(self.root / "out", self.data)
        with self.assertRaises(FileExistsError):
            backup.restore_backup(archive, self.data)

    def test_force_moves_old_data_aside_instead_of_deleting_it(self):
        archive = backup.create_backup(self.root / "out", self.data)
        (self.data / "storage" / "org1" / "a.txt").write_text("تغییر کرده", encoding="utf-8")
        backup.restore_backup(archive, self.data, force=True)
        aside = list(self.data.glob("before-restore-*"))
        self.assertEqual(len(aside), 1)
        self.assertEqual((aside[0] / "storage" / "org1" / "a.txt").read_text(encoding="utf-8"), "تغییر کرده")
        self.assertEqual((self.data / "storage" / "org1" / "a.txt").read_text(encoding="utf-8"), "فایل اصلی")

    def test_tampered_database_is_detected(self):
        archive = backup.create_backup(self.root / "out", self.data)
        tampered = self.root / "tampered.zip"
        with zipfile.ZipFile(archive) as src, zipfile.ZipFile(tampered, "w") as dst:
            for item in src.infolist():
                payload = src.read(item.filename)
                if item.filename == "orgmind.db":
                    payload = payload[:-1] + bytes([payload[-1] ^ 0xFF])
                dst.writestr(item, payload)
        with self.assertRaises(backup.BackupError):
            backup.verify_backup(tampered)

    def test_unsafe_paths_are_rejected(self):
        archive = backup.create_backup(self.root / "out", self.data)
        evil = self.root / "evil.zip"
        with zipfile.ZipFile(archive) as src, zipfile.ZipFile(evil, "w") as dst:
            for item in src.infolist():
                dst.writestr(item, src.read(item.filename))
            dst.writestr("../escaped.txt", "x")
        with self.assertRaises(backup.BackupError):
            backup.verify_backup(evil)
        with self.assertRaises(backup.BackupError):
            backup.restore_backup(evil, self.root / "target2")
        self.assertFalse((self.root / "escaped.txt").exists())

    def test_non_backup_zip_and_non_zip_are_rejected(self):
        junk = self.root / "junk.zip"
        with zipfile.ZipFile(junk, "w") as z:
            z.writestr("hello.txt", "hi")
        with self.assertRaises(backup.BackupError):
            backup.verify_backup(junk)
        notzip = self.root / "x.zip"
        notzip.write_bytes(b"not a zip")
        with self.assertRaises(backup.BackupError):
            backup.verify_backup(notzip)

    def test_missing_database_is_reported(self):
        with self.assertRaises(backup.BackupError):
            backup.create_backup(self.root / "out", self.root / "empty")


if __name__ == "__main__":
    unittest.main()
