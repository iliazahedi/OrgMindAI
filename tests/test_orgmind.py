import tempfile
import unittest
from pathlib import Path

from orgmind.chunker import chunk_units
from orgmind.database import create_organization, initialize_database, insert_document, search_chunks
from orgmind.normalization import normalize_persian


class OrgMindCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_orgmind.db"
        initialize_database(self.db_path)
        self.org_a = create_organization("دانشگاه آزمایشی", self.db_path)
        self.org_b = create_organization("شرکت آزمایشی", self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_persian_normalization(self):
        self.assertEqual(normalize_persian("كتاب يكي"), "کتاب یکی")

    def test_chunker_preserves_page(self):
        units = [{"page_number": 7, "section_label": None, "text": "الف " * 500}]
        chunks = chunk_units(units, chunk_size=300, overlap=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk["page_number"] == 7 for chunk in chunks))

    def test_search_is_organization_scoped(self):
        document = {
            "id": "doc-a", "organization_id": self.org_a, "title": "آیین نامه آموزشی",
            "original_filename": "rules.pdf", "stored_path": "unused",
            "file_extension": ".pdf", "sha256": "hash-a", "status": "indexed", "version": 1,
        }
        chunks = [{
            "chunk_index": 0, "page_number": 3, "section_label": "ماده ۵",
            "content": "شرایط مرخصی تحصیلی دانشجویان در این ماده توضیح داده شده است.",
            "extraction_method": "pdf_text",
        }]
        insert_document(document, chunks, self.db_path)
        found_a = search_chunks(self.org_a, "شرایط مرخصی تحصیلی", db_path=self.db_path)
        found_b = search_chunks(self.org_b, "شرایط مرخصی تحصیلی", db_path=self.db_path)
        self.assertEqual(len(found_a), 1)
        self.assertEqual(found_a[0]["page_number"], 3)
        self.assertEqual(found_b, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
