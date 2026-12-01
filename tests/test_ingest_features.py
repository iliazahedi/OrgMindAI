import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from orgmind import extractors
from orgmind.database import create_organization, get_document, list_documents, search_chunks
from orgmind.ingest import ingest_file
from orgmind.security import UploadValidationError


def page(i):
    return (
        f"www.homework.ir\n- {i} -\n"
        f"ماده {i} - کارمند شماره {i} موظف است گزارش ماهانه مربوط به بخش خود را تحویل دهد.\n"
        "تبصره - تأخیر بیش از سه روز مشمول جریمه است و رسیدگی به آن با کمیته انضباطی خواهد بود."
    )


class IngestFeatureTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.db = self.dir / "t.db"
        self.storage = self.dir / "storage"
        self.org = create_organization("سازمان", db_path=self.db)
        self.pdf = self.dir / "book.pdf"
        self.pdf.write_bytes(b"%PDF-1.4 placeholder")

    def tearDown(self):
        self._tmp.cleanup()

    def _ingest_pdf(self, pages, **kwargs):
        with patch.object(extractors, "_read_pdf_pages", return_value=pages), \
             patch.object(extractors._PdfOcr, "run", return_value=""):
            return ingest_file(
                organization_id=self.org, file_path=self.pdf, title="کتاب",
                original_filename="book.pdf", db_path=self.db, storage_dir=self.storage, **kwargs,
            )

    def test_running_headers_are_stripped_and_reported(self):
        result = self._ingest_pdf([page(i) for i in range(1, 9)])
        self.assertEqual(result["status"], "indexed")
        self.assertTrue(any("سرصفحه" in w for w in result["warnings"]))
        self.assertEqual(search_chunks(self.org, "homework", db_path=self.db), [])
        self.assertTrue(search_chunks(self.org, "گزارش ماهانه", db_path=self.db))

    def test_legal_metadata_is_stored_with_the_document(self):
        result = self._ingest_pdf(
            [page(i) for i in range(1, 6)],
            legal_status="draft", approved_at="1403/05/12", doc_number="77", notes="نسخه اولیه",
        )
        doc = get_document(self.org, result["document"]["id"], self.db)
        self.assertEqual((doc["legal_status"], doc["approved_at"], doc["doc_number"], doc["notes"]),
                         ("draft", "1403/05/12", "77", "نسخه اولیه"))

    def test_repealed_upload_is_not_searchable_by_default(self):
        self._ingest_pdf([page(i) for i in range(1, 6)], legal_status="repealed")
        self.assertEqual(search_chunks(self.org, "گزارش ماهانه", db_path=self.db), [])
        self.assertTrue(search_chunks(self.org, "گزارش ماهانه", db_path=self.db, include_inactive=True))

    def test_progress_callback_reports_every_page(self):
        calls = []
        self._ingest_pdf([page(i) for i in range(1, 6)], progress_callback=lambda *a: calls.append(a))
        self.assertEqual([c[1] for c in calls], [1, 2, 3, 4, 5])
        self.assertTrue(all(c[0] == "extract" and c[2] == 5 for c in calls))

    def test_fake_pdf_is_refused_before_anything_is_stored(self):
        fake = self.dir / "fake.pdf"
        fake.write_bytes(b"MZ not a pdf at all")
        with self.assertRaises(UploadValidationError):
            ingest_file(organization_id=self.org, file_path=fake, db_path=self.db, storage_dir=self.storage)
        self.assertEqual(list_documents(self.org, self.db), [])
        self.assertFalse(self.storage.exists() and any(self.storage.rglob("*.pdf")))

    def test_embedding_failure_does_not_block_ingestion(self):
        def broken(texts):
            raise RuntimeError("Ollama خاموش است")

        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": "m"}), \
             patch("orgmind.embeddings.ollama_embed", broken):
            result = self._ingest_pdf([page(i) for i in range(1, 6)])
        self.assertEqual(result["status"], "indexed")
        self.assertTrue(any("embed_index.py" in w for w in result["warnings"]))

    def test_embeddings_are_built_during_ingest_when_enabled(self):
        import sqlite3

        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": "m"}), \
             patch("orgmind.embeddings.ollama_embed", lambda texts: [[1.0, 0.0, 0.5] for _ in texts]):
            result = self._ingest_pdf([page(i) for i in range(1, 6)])
        con = sqlite3.connect(self.db)
        count = con.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
        con.close()
        self.assertEqual(count, result["chunk_count"])


if __name__ == "__main__":
    unittest.main()
