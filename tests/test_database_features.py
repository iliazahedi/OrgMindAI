import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from orgmind.database import (
    create_organization,
    delete_document,
    get_document,
    get_document_chunks,
    initialize_database,
    insert_document,
    list_documents,
    query_terms,
    search_chunks,
    update_document_metadata,
)


def _doc(org, doc_id, title="سند", **extra):
    base = {
        "id": doc_id, "organization_id": org, "title": title,
        "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
        "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1,
    }
    base.update(extra)
    return base


def _chunk(index, text, label=None, page=1):
    return {"chunk_index": index, "page_number": page, "section_label": label,
            "content": text, "extraction_method": "text"}


class DatabaseFeatureTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_repealed_and_superseded_documents_are_hidden_by_default(self):
        insert_document(_doc(self.org, "old", legal_status="repealed"),
                        [_chunk(0, "مرخصی استحقاقی بیست روز است")], self.db)
        insert_document(_doc(self.org, "mid", legal_status="superseded"),
                        [_chunk(0, "مرخصی استحقاقی بیست و دو روز است")], self.db)
        insert_document(_doc(self.org, "new", legal_status="active"),
                        [_chunk(0, "مرخصی استحقاقی بیست و چهار روز است")], self.db)
        hits = search_chunks(self.org, "مرخصی استحقاقی", db_path=self.db)
        self.assertEqual([h["document_id"] for h in hits], ["new"])
        everything = search_chunks(self.org, "مرخصی استحقاقی", db_path=self.db, include_inactive=True)
        self.assertEqual({h["document_id"] for h in everything}, {"old", "mid", "new"})

    def test_draft_documents_are_still_searchable(self):
        insert_document(_doc(self.org, "dr", legal_status="draft"),
                        [_chunk(0, "پیش‌نویس آیین‌نامه انضباطی")], self.db)
        self.assertEqual(len(search_chunks(self.org, "آیین‌نامه انضباطی", db_path=self.db)), 1)

    def test_invalid_legal_status_is_refused(self):
        with self.assertRaises(ValueError):
            insert_document(_doc(self.org, "x", legal_status="weird"), [_chunk(0, "متن")], self.db)

    def test_metadata_can_be_updated_and_changes_search(self):
        insert_document(_doc(self.org, "m1", title="قدیمی"), [_chunk(0, "جریمه دیرکرد دو درصد")], self.db)
        updated = update_document_metadata(
            self.org, "m1", title="  عنوان   تازه ", legal_status="repealed",
            approved_at="1403/01/01", doc_number=" 55 ", db_path=self.db,
        )
        self.assertEqual(updated["title"], "عنوان تازه")
        self.assertEqual(updated["legal_status"], "repealed")
        self.assertEqual(updated["doc_number"], "55")
        self.assertEqual(search_chunks(self.org, "جریمه دیرکرد", db_path=self.db), [])

    def test_metadata_update_is_organization_scoped(self):
        other = create_organization("دیگر", db_path=self.db)
        insert_document(_doc(self.org, "m2"), [_chunk(0, "متن")], self.db)
        self.assertIsNone(update_document_metadata(other, "m2", title="هک", db_path=self.db))
        self.assertEqual(get_document(self.org, "m2", self.db)["title"], "سند")

    def test_empty_title_is_refused(self):
        insert_document(_doc(self.org, "m3"), [_chunk(0, "متن")], self.db)
        with self.assertRaises(ValueError):
            update_document_metadata(self.org, "m3", title="   ", db_path=self.db)

    def test_old_database_without_legal_columns_is_migrated(self):
        old = Path(self._tmp.name) / "old.db"
        con = sqlite3.connect(old)
        con.executescript("""
            CREATE TABLE organizations (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE documents (id TEXT PRIMARY KEY, organization_id TEXT NOT NULL, title TEXT NOT NULL,
              original_filename TEXT NOT NULL, stored_path TEXT NOT NULL, file_extension TEXT NOT NULL,
              sha256 TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'indexed', version INTEGER NOT NULL DEFAULT 1,
              uploaded_at TEXT NOT NULL);
            INSERT INTO organizations VALUES ('o1', 'قدیمی', '2025-01-01');
            INSERT INTO documents VALUES ('d1','o1','سند قدیمی','a.txt','a.txt','.txt','h','indexed',1,'2025-01-01');
        """)
        con.commit()
        con.close()
        initialize_database(old)
        docs = list_documents("o1", old)
        self.assertEqual(docs[0]["legal_status"], "active")

    def test_coverage_counts_matched_query_terms(self):
        insert_document(_doc(self.org, "c1"), [
            _chunk(0, "کارمند مرخصی استحقاقی سالانه دارد", "ماده 5"),
            _chunk(1, "ساعت کار هفتگی چهل و چهار ساعت است"),
        ], self.db)
        hits = search_chunks(self.org, "کارمند مرخصی سالانه چقدر", db_path=self.db)
        best = hits[0]
        self.assertIn("مرخصی", best["content"])
        self.assertGreaterEqual(best["coverage"], 0.74)   # 3 of 4 terms
        self.assertLessEqual(best["coverage"], 0.76)

    def test_article_phrase_counts_for_coverage(self):
        insert_document(_doc(self.org, "c2"), [_chunk(0, "متن بند", "ماده 12")], self.db)
        hit = search_chunks(self.org, "ماده ۱۲", db_path=self.db)[0]
        self.assertEqual(hit["coverage"], 1.0)

    def test_query_terms_splits_phrases_and_tokens(self):
        phrases, tokens = query_terms("ماده ۵ درباره مرخصی چیست؟")
        self.assertEqual(phrases, [("ماده", "5")])
        self.assertIn("مرخصی", tokens)
        self.assertNotIn("چیست", tokens)

    def test_delete_uses_rowid_index_and_removes_everything(self):
        insert_document(_doc(self.org, "k1"), [_chunk(0, "کلمه یگانه الف"), _chunk(1, "کلمه یگانه ب")], self.db)
        insert_document(_doc(self.org, "k2"), [_chunk(0, "کلمه یگانه ج")], self.db)
        self.assertIsNotNone(delete_document(self.org, "k1", self.db))
        hits = search_chunks(self.org, "یگانه", db_path=self.db)
        self.assertEqual([h["document_id"] for h in hits], ["k2"])
        con = sqlite3.connect(self.db)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0], 1)
        con.close()

    def test_fts_rowid_matches_chunk_id(self):
        insert_document(_doc(self.org, "r1"), [_chunk(0, "الف"), _chunk(1, "ب")], self.db)
        con = sqlite3.connect(self.db)
        ids = {r[0] for r in con.execute("SELECT id FROM chunks")}
        fts_ids = {r[0] for r in con.execute("SELECT rowid FROM chunks_fts")}
        con.close()
        self.assertEqual(ids, fts_ids)

    def test_document_chunks_can_be_listed_per_page(self):
        insert_document(_doc(self.org, "p1"), [
            _chunk(0, "صفحه یک", page=1), _chunk(1, "صفحه دو الف", page=2), _chunk(2, "صفحه دو ب", page=2),
        ], self.db)
        page2 = get_document_chunks(self.org, "p1", 2, self.db)
        self.assertEqual([c["content"] for c in page2], ["صفحه دو الف", "صفحه دو ب"])
        self.assertEqual(len(get_document_chunks(self.org, "p1", db_path=self.db)), 3)
        other = create_organization("دیگر", db_path=self.db)
        self.assertEqual(get_document_chunks(other, "p1", db_path=self.db), [])


if __name__ == "__main__":
    unittest.main()
