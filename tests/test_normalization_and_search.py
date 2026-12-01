import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from orgmind.database import (
    _fts_query,
    create_organization,
    delete_document,
    initialize_database,
    insert_document,
    list_documents,
    reindex_fts,
    search_chunks,
)
from orgmind.normalization import normalize_persian, repair_extracted_text


class NormalizationTests(unittest.TestCase):

    def test_digits_are_unified(self):
        self.assertEqual(normalize_persian("ماده ۵"), normalize_persian("ماده 5"))
        self.assertEqual(normalize_persian("ماده ٥"), "ماده 5")

    def test_heh_doachashmee_becomes_heh(self):
        self.assertEqual(normalize_persian("ھزار"), "هزار")

    def test_presentation_forms_are_repaired_for_display(self):
        # «ﻧﺷﺳﺗن» written with Arabic presentation forms
        self.assertEqual(repair_extracted_text("ﻧﺷﺳﺗن"), "نشستن")

    def test_invisible_marks_and_controls_removed(self):
        raw = "\u200fwww.example.ir\u200e\x01\x02 متن"
        self.assertEqual(repair_extracted_text(raw), "www.example.ir متن")


class QueryBuilderTests(unittest.TestCase):

    def test_question_mark_does_not_stick_to_word(self):
        query = _fts_query("آیا ثبات‌ها استفاده می‌شوند؟")
        self.assertNotIn("؟", query)

    def test_single_digit_article_number_is_kept(self):
        query = _fts_query("ماده ۵ چیست؟")
        self.assertEqual(query, '"ماده 5"')

    def test_stopwords_are_removed(self):
        query = _fts_query("آیا در معماری کامپیوتر از ثبات استفاده می‌شود؟")
        for stop in ('"آیا"', '"در"', '"از"', '"می"'):
            self.assertNotIn(stop, query)
        self.assertIn('"معماری"', query)

    def test_only_stopwords_falls_back_to_tokens(self):
        self.assertEqual(_fts_query("چیست؟"), '"چیست"')

    def test_operators_are_neutralized(self):
        query = _fts_query('NEAR(a b) OR "x" AND *')
        self.assertNotIn("NEAR(", query)


def _doc(org_id, doc_id, title="سند"):
    return {
        "id": doc_id, "organization_id": org_id, "title": title,
        "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
        "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1,
    }


def _chunk(index, text, label=None, page=1):
    return {
        "chunk_index": index, "unit_index": 0, "page_number": page,
        "section_label": label, "content": text, "extraction_method": "text",
    }


class SearchBehaviourTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "test.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان آزمایشی", db_path=self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_persian_digits_in_document_match_ascii_digits_in_question(self):
        insert_document(
            _doc(self.org, "d1"),
            [_chunk(0, "ماده ۵ - مرخصی استحقاقی سالانه ۲۴ روز است.", label="ماده 5")],
            self.db,
        )
        insert_document(
            _doc(self.org, "d2"),
            [_chunk(0, "ماده ۷ - ساعت کار هفتگی ۴۴ ساعت است.", label="ماده 7")],
            self.db,
        )
        hits = search_chunks(self.org, "ماده 5 چه می‌گوید؟", limit=3, db_path=self.db)
        self.assertTrue(hits)
        self.assertIn("مرخصی", hits[0]["content"])

    def test_section_label_is_searchable_even_if_not_in_text(self):
        insert_document(
            _doc(self.org, "d3"),
            [_chunk(0, "حداکثر مدت استفاده شش ماه است.", label="ماده 12")],
            self.db,
        )
        hits = search_chunks(self.org, "ماده ۱۲", limit=3, db_path=self.db)
        self.assertEqual(len(hits), 1)

    def test_old_index_is_rebuilt_automatically(self):
        import sqlite3
        insert_document(
            _doc(self.org, "d4"),
            [_chunk(0, "ماده ۹ - جریمه دیرکرد")],
            self.db,
        )
        # Simulate a database created by an older version: stale index + old version tag.
        con = sqlite3.connect(self.db)
        con.execute("DELETE FROM chunks_fts")
        con.execute("UPDATE meta SET value = '1' WHERE key = 'index_version'")
        con.commit()
        con.close()

        hits = search_chunks(self.org, "جریمه دیرکرد", limit=3, db_path=self.db)
        self.assertEqual(len(hits), 1)

    def test_reindex_returns_chunk_count(self):
        insert_document(_doc(self.org, "d5"), [_chunk(0, "الف"), _chunk(1, "ب ج")], self.db)
        self.assertEqual(reindex_fts(self.db), 2)

    def test_delete_document_removes_chunks_and_index_rows(self):
        insert_document(_doc(self.org, "d6"), [_chunk(0, "متن یگانه برای حذف")], self.db)
        removed = delete_document(self.org, "d6", self.db)
        self.assertIsNotNone(removed)
        self.assertEqual(search_chunks(self.org, "یگانه", limit=3, db_path=self.db), [])
        self.assertEqual(list_documents(self.org, db_path=self.db), [])

    def test_delete_document_is_organization_scoped(self):
        other = create_organization("سازمان دیگر", db_path=self.db)
        insert_document(_doc(self.org, "d7"), [_chunk(0, "متن")], self.db)
        self.assertIsNone(delete_document(other, "d7", self.db))
        self.assertEqual(len(list_documents(self.org, db_path=self.db)), 1)


if __name__ == "__main__":
    unittest.main()
