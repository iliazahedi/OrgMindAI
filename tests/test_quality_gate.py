import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import orgmind.extractors as extractors
from orgmind.database import create_organization, list_documents, search_chunks
from orgmind.ingest import ingest_file
from orgmind.quality import assess_units, classify_page, classify_unit

GOOD_PAGE = "این صفحه شامل متن فارسی معمولی است و همه کلمه‌ها جدا از هم نوشته شده‌اند."
GARBLED_PAGE = "www.homework.ir\n" + "".join(chr(i) for i in range(1, 30)) * 3


class ClassifierTests(unittest.TestCase):

    def test_normal_text_is_ok(self):
        self.assertEqual(classify_page(GOOD_PAGE), "ok")

    def test_control_characters_are_garbled(self):
        self.assertEqual(classify_page(GARBLED_PAGE), "garbled")

    def test_page_number_only_is_empty(self):
        self.assertEqual(classify_page("۴"), "empty")
        self.assertEqual(classify_page("  12  \n"), "empty")

    def test_small_real_text_is_short_not_empty(self):
        # a title slide / small table must not be thrown away
        self.assertEqual(classify_page("فصل سوم: ثبات‌ها"), "short")
        self.assertEqual(classify_page("0 0 1 1\n0 1 1 1"), "short")

    def test_glued_words_are_suspect(self):
        self.assertEqual(classify_page("نشستنشبنمرویچمنهاوبرگهایسبزدرباغ" * 4), "suspect")

    def test_short_non_pdf_unit_is_not_rejected(self):
        self.assertEqual(classify_unit("نام: علی"), "ok")
        self.assertEqual(classify_unit("   "), "empty")


class DocumentAssessmentTests(unittest.TestCase):

    def _units(self, texts):
        return [{"page_number": i, "text": t, "quality": classify_page(t)}
                for i, t in enumerate(texts, start=1)]

    def test_all_good(self):
        report = assess_units(self._units([GOOD_PAGE + str(i) for i in range(10)]))
        self.assertEqual(report["verdict"], "ok")

    def test_watermark_on_every_page_is_unreadable(self):
        # The real-world failure: same watermark text on all pages.
        watermark = "www.homework.ir مشاوره و انجام پروژه های دانشجویی"
        report = assess_units(self._units([watermark] * 30))
        self.assertEqual(report["verdict"], "unreadable")
        self.assertEqual(report["reason"], "duplicate_pages")

    def test_mostly_garbled_is_unreadable(self):
        texts = [GOOD_PAGE] + [GARBLED_PAGE] * 9
        self.assertEqual(assess_units(self._units(texts))["verdict"], "unreadable")

    def test_some_bad_pages_is_partial_and_lists_them(self):
        texts = [GOOD_PAGE + str(i) for i in range(7)] + [GARBLED_PAGE] * 3
        report = assess_units(self._units(texts))
        self.assertEqual(report["verdict"], "partial")
        self.assertEqual(report["bad_pages"], [8, 9, 10])
        self.assertEqual(len(report["good_units"]), 7)

    def test_empty_document(self):
        self.assertEqual(assess_units([])["verdict"], "unreadable")

    def test_short_pages_count_as_readable(self):
        texts = [GOOD_PAGE + str(i) for i in range(6)] + ["فصل سوم: ثبات‌ها", "0 0 1 1\n0 1 1 1"]
        report = assess_units(self._units(texts))
        self.assertEqual(report["verdict"], "ok")
        self.assertEqual(report["bad_pages"], [])

    def test_non_pdf_units_skip_the_duplicate_rule(self):
        units = [{"section_label": f"Sheet{i}", "text": "نام: علی"} for i in range(8)]
        self.assertEqual(assess_units(units)["verdict"], "ok")


class PdfExtractionFlowTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.pdf = self.dir / "book.pdf"
        self.pdf.write_bytes(b"%PDF-1.4 placeholder")

    def tearDown(self):
        self._tmp.cleanup()

    def test_garbled_page_is_retried_with_ocr_and_recovered(self):
        pages = [GOOD_PAGE, GARBLED_PAGE]
        with patch.object(extractors, "_read_pdf_pages", return_value=pages), \
             patch.object(extractors._PdfOcr, "run", return_value="متن بازیابی‌شده با OCR که کاملاً خوانا است."):
            units, warnings = extractors.extract_file(self.pdf)
        self.assertEqual([u["extraction_method"] for u in units], ["pdf_text", "ocr"])
        self.assertTrue(all(u["quality"] == "ok" for u in units))

    def test_garbled_page_without_ocr_stays_flagged(self):
        with patch.object(extractors, "_read_pdf_pages", return_value=[GOOD_PAGE, GARBLED_PAGE]), \
             patch.object(extractors._PdfOcr, "run", return_value=""):
            units, _ = extractors.extract_file(self.pdf)
        self.assertEqual(units[1]["quality"], "garbled")

    def test_presentation_forms_and_digits_are_repaired_in_extraction(self):
        raw = "ﻧﺷﺳﺗن ﺷﺑﻧم روی ﭼﻣنھﺎ در صبح زود و ﺑﺎﻏﭼﮫ ﺳﺑز اﺳت"
        with patch.object(extractors, "_read_pdf_pages", return_value=[raw]):
            units, _ = extractors.extract_file(self.pdf)
        self.assertIn("نشستن شبنم", units[0]["text"])
        self.assertNotIn("ھ", units[0]["text"])


class IngestQualityGateTests(unittest.TestCase):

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

    def _ingest(self, pages):
        with patch.object(extractors, "_read_pdf_pages", return_value=pages), \
             patch.object(extractors._PdfOcr, "run", return_value=""):
            return ingest_file(
                organization_id=self.org, file_path=self.pdf, title="کتاب",
                original_filename="book.pdf", db_path=self.db, storage_dir=self.storage,
            )

    def test_watermark_only_pdf_is_refused_and_nothing_is_stored(self):
        result = self._ingest(["www.homework.ir مشاوره و انجام پروژه های دانشجویی"] * 30)
        self.assertEqual(result["status"], "poor_quality")
        self.assertTrue(any("OCR" in w for w in result["warnings"]))
        self.assertEqual(list_documents(self.org, db_path=self.db), [])
        self.assertFalse(self.storage.exists() and any(self.storage.rglob("*.pdf")))

    def test_partially_readable_pdf_is_indexed_as_partial(self):
        pages = [f"{GOOD_PAGE} شماره {i} با موضوع منحصر{i}" for i in range(8)] + [GARBLED_PAGE] * 2
        result = self._ingest(pages)
        self.assertEqual(result["status"], "indexed")
        self.assertEqual(result["document"]["status"], "partial")
        self.assertEqual(list_documents(self.org, db_path=self.db)[0]["status"], "partial")
        self.assertTrue(any("2 صفحه" in w for w in result["warnings"]))
        self.assertTrue(search_chunks(self.org, "منحصر3", limit=3, db_path=self.db))

    def test_fully_readable_pdf_is_plain_indexed(self):
        pages = [f"{GOOD_PAGE} صفحه {i} موضوع‌{i}" for i in range(5)]
        result = self._ingest(pages)
        self.assertEqual(result["status"], "indexed")
        self.assertEqual(result["document"]["status"], "indexed")

    def test_warning_is_not_repeated_per_page(self):
        with patch.object(extractors, "_read_pdf_pages", return_value=[GARBLED_PAGE] * 40):
            _, warnings = extractors.extract_file(self.pdf)
        self.assertEqual(len(warnings), len(set(warnings)))


if __name__ == "__main__":
    unittest.main()
