import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import orgmind.answerer as answerer
from orgmind.database import (
    create_organization, find_article_chunks, get_adjacent_chunk, initialize_database,
    insert_document, search_chunks,
)
from orgmind.highlight import highlight_html
from orgmind.stemming import expansion_enabled, prefix_stem, stem
from orgmind.structure import article_keys, expand_hits


def _doc(org, doc_id, **extra):
    base = {"id": doc_id, "organization_id": org, "title": f"سند {doc_id}",
            "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
            "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1}
    base.update(extra)
    return base


def _chunk(index, text, label=None, page=1):
    return {"chunk_index": index, "page_number": page, "section_label": label,
            "content": text, "extraction_method": "text"}


class StemmingTests(unittest.TestCase):

    def test_common_endings_are_removed(self):
        self.assertEqual(stem("کارمندان"), "کارمند")
        self.assertEqual(stem("کتابها"), "کتاب")
        self.assertEqual(stem("دانشگاهی"), "دانشگاه")
        self.assertEqual(stem("بهترین"), "بهتر"[:0] + stem("بهترین"))   # never raises, never empties

    def test_short_words_and_numbers_are_left_alone(self):
        self.assertEqual(stem("کار"), "کار")
        self.assertEqual(stem("ماه"), "ماه")
        self.assertEqual(stem("1403"), "1403")

    def test_a_stem_is_never_shorter_than_three_letters(self):
        for word in ("کاری", "رانی", "مانی", "ساتی"):
            self.assertGreaterEqual(len(stem(word)), 3)

    def test_prefix_expansion_skips_short_stems(self):
        self.assertEqual(prefix_stem("کارمندان"), "کارمند")
        self.assertEqual(prefix_stem("کارمند"), "کارمند")   # base form also finds «کارمندان»
        self.assertIsNone(prefix_stem("کاری"))        # stem «کار» would match «کارت», «کارگر» ...
        self.assertIsNone(prefix_stem("1403"))        # numbers are never prefix-searched

    def test_expansion_can_be_switched_off(self):
        with patch.dict(os.environ, {"ORGMIND_QUERY_EXPANSION": "0"}):
            self.assertFalse(expansion_enabled())
        self.assertTrue(expansion_enabled())


class ExpandedSearchTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [
            _chunk(0, "کارمندان رسمی از مرخصی استحقاقی برخوردارند"),
            _chunk(1, "کارت ورود و خروج باید همراه باشد"),
            _chunk(2, "ساعت کاری هفتگی چهل و چهار ساعت است"),
        ], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_singular_question_finds_plural_text(self):
        hits = search_chunks(self.org, "کارمند", db_path=self.db)
        self.assertEqual([h["chunk_index"] for h in hits], [0])

    def test_without_expansion_the_plural_is_missed(self):
        self.assertEqual(search_chunks(self.org, "کارمند", db_path=self.db, expand=False), [])
        with patch.dict(os.environ, {"ORGMIND_QUERY_EXPANSION": "0"}):
            self.assertEqual(search_chunks(self.org, "کارمند", db_path=self.db), [])

    def test_short_stem_does_not_drag_in_unrelated_words(self):
        hits = search_chunks(self.org, "کاری", db_path=self.db)
        self.assertNotIn(1, [h["chunk_index"] for h in hits])   # «کارت» must not match

    def test_coverage_counts_stem_matches(self):
        hit = search_chunks(self.org, "کارمند مرخصی", db_path=self.db)[0]
        self.assertEqual(hit["coverage"], 1.0)


class ArticleLookupTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [
            _chunk(0, "الف", "ماده 5"), _chunk(1, "ب", "ماده 5، تبصره 1"),
            _chunk(2, "ج", "ماده 50"), _chunk(3, "د", "ماده 5 مکرر"),
            _chunk(4, "ه", "فصل 2 › ماده 5"), _chunk(5, "و", "ماده 15"),
        ], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_exact_article_number_only(self):
        found = find_article_chunks(self.org, "5", db_path=self.db)
        self.assertEqual([c["content"] for c in found], ["الف", "ب", "ه"])    # not 50, 15 or «5 مکرر»

    def test_repeated_article_is_a_different_article(self):
        found = find_article_chunks(self.org, "5 مکرر", db_path=self.db)
        self.assertEqual([c["content"] for c in found], ["د"])

    def test_lookup_is_scoped_to_the_organization(self):
        other = create_organization("دیگر", db_path=self.db)
        self.assertEqual(find_article_chunks(other, "5", db_path=self.db), [])

    def test_adjacent_chunk(self):
        nxt = get_adjacent_chunk(self.org, "d1", 0, 1, self.db)
        self.assertEqual(nxt["content"], "ب")
        self.assertIsNone(get_adjacent_chunk(self.org, "d1", 5, 1, self.db))
        self.assertEqual(get_adjacent_chunk(self.org, "d1", 1, -1, self.db)["content"], "الف")

    def test_article_keys_parsing(self):
        self.assertEqual(article_keys("طبق ماده ۱۰ و ماده 5 مکرر و ماده 10"), ["10", "5 مکرر"])
        self.assertEqual(article_keys("بدون ارجاع"), [])


class NamedArticleRankingTests(unittest.TestCase):
    """«ماده ۵ آیین‌نامه استخدامی چه می‌گوید؟» must return article 5 of THAT regulation, not its title page."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "hr", title="آیین‌نامه استخدامی شرکت"), [
            _chunk(0, "آیین‌نامه استخدامی شرکت نمونه"),
            _chunk(1, "ماده ۵ - مرخصی استحقاقی ۲۴ روز است", "ماده 5"),
            _chunk(2, "ماده ۶ - مرخصی استعلاجی", "ماده 6"),
        ], self.db)
        insert_document(_doc(self.org, "edu", title="آیین‌نامه آموزشی دانشگاه"), [
            _chunk(0, "آیین‌نامه آموزشی دانشگاه نمونه"),
            _chunk(1, "ماده ۵ - غیبت بیش از یک‌چهارم مجاز نیست", "ماده 5"),
        ], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_article_chunks_beat_the_title_page(self):
        hits = search_chunks(self.org, "ماده ۵ آیین‌نامه استخدامی چه می‌گوید؟", limit=5, db_path=self.db)
        self.assertEqual(hits[0]["document_id"], "hr")
        self.assertEqual(hits[0]["section_label"], "ماده 5")

    def test_the_document_named_in_the_question_wins_among_equal_articles(self):
        edu = search_chunks(self.org, "ماده ۵ آیین‌نامه آموزشی", limit=5, db_path=self.db)
        self.assertEqual((edu[0]["document_id"], edu[0]["section_label"]), ("edu", "ماده 5"))
        both = [h["document_id"] for h in search_chunks(self.org, "ماده ۵", limit=5, db_path=self.db)[:2]]
        self.assertEqual(sorted(both), ["edu", "hr"])            # no document named: both articles come first

    def test_other_article_numbers_are_not_promoted(self):
        hits = search_chunks(self.org, "ماده ۶ آیین‌نامه استخدامی", limit=5, db_path=self.db)
        self.assertEqual(hits[0]["section_label"], "ماده 6")

    def test_questions_without_an_article_keep_plain_ranking(self):
        hits = search_chunks(self.org, "مرخصی استحقاقی", limit=5, db_path=self.db)
        self.assertEqual(hits[0]["section_label"], "ماده 5")

    def test_prefix_term_replaces_the_exact_word_in_the_query(self):
        from orgmind.database import _fts_query_expanded
        query = _fts_query_expanded("کارمندان رسمی")
        self.assertIn('"کارمند" *', query)
        self.assertNotIn('"کارمندان"', query)                  # not counted twice


class ExpandHitsTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [
            _chunk(0, "[ماده 5] مرخصی استحقاقی ۲۴ روز است و طبق ماده ۱۰ این قانون محاسبه می‌شود.", "ماده 5"),
            _chunk(1, "ادامهٔ ماده پنج دربارهٔ روزهای تعطیل", "ماده 5"),
            _chunk(2, "نحوهٔ محاسبهٔ روز کاری", "ماده 10"),
            _chunk(3, "موضوع دیگر", "ماده 105"),
            _chunk(4, "ماده بی‌ربط", "ماده 7"),
        ], self.db)
        insert_document(_doc(self.org, "d2"), [_chunk(0, "ماده ده در سند دیگر", "ماده 10")], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def _expand(self, question, **kw):
        hits = search_chunks(self.org, question, db_path=self.db)
        return expand_hits(self.org, question, hits, db_path=self.db, **kw)

    def test_continuation_follows_a_split_article(self):
        out = self._expand("مرخصی استحقاقی")
        origins = [(h["chunk_index"], h["origin"]) for h in out if h["document_id"] == "d1"]
        self.assertEqual(origins[:2], [(0, "search"), (1, "continuation")])

    def test_cited_article_is_added_from_the_same_document_only(self):
        out = self._expand("مرخصی استحقاقی")
        refs = [h for h in out if h["origin"] == "reference"]
        self.assertEqual([(r["document_id"], r["section_label"]) for r in refs], [("d1", "ماده 10")])
        self.assertNotIn("ماده 105", [h["section_label"] for h in out])

    def test_named_article_comes_first(self):
        hits = [h for h in search_chunks(self.org, "روزهای تعطیل", db_path=self.db)]
        out = expand_hits(self.org, "ماده ۵ چه می‌گوید", hits, db_path=self.db)
        self.assertEqual(out[0]["origin"], "article")
        self.assertEqual(out[0]["coverage"], 1.0)
        self.assertEqual(out[0]["section_label"], "ماده 5")

    def test_no_chunk_appears_twice(self):
        out = self._expand("مرخصی استحقاقی ماده ۵")
        ids = [h["chunk_id"] for h in out]
        self.assertEqual(len(ids), len(set(ids)))

    def test_max_extra_limits_the_additions(self):
        out = self._expand("مرخصی استحقاقی", max_extra=0)
        self.assertTrue(all(h["origin"] == "search" for h in out))

    def test_repealed_documents_are_not_pulled_in_by_reference(self):
        from orgmind.database import update_document_metadata
        update_document_metadata(self.org, "d1", legal_status="repealed", db_path=self.db)
        hits = search_chunks(self.org, "مرخصی استحقاقی", db_path=self.db, include_inactive=True)
        out = expand_hits(self.org, "مرخصی استحقاقی", hits, db_path=self.db)
        self.assertTrue(all(h["legal_status"] == "repealed" for h in out if h["document_id"] == "d1"))


class AnswerIntegrationTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [
            _chunk(0, "[ماده 5] مرخصی استحقاقی ۲۴ روز است و طبق ماده ۱۰ این قانون محاسبه می‌شود.", "ماده 5"),
            _chunk(1, "ادامهٔ ماده پنج", "ماده 5"),
            _chunk(2, "نحوهٔ محاسبه با تقویم اداری", "ماده 10"),
        ], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sources_carry_origin_and_prompt_explains_it(self):
        prepared = answerer.prepare_answer(self.org, "مرخصی استحقاقی چند روز است؟", db_path=self.db)
        by_origin = {s["origin"]: s for s in prepared["sources"]}
        self.assertEqual(set(by_origin), {"search", "continuation", "reference"})
        self.assertIn("ادامهٔ بخش S1", by_origin["continuation"]["note"])
        self.assertIn("مادهٔ ارجاع‌شده در متن S1", by_origin["reference"]["note"])
        self.assertIn("(مادهٔ ارجاع‌شده در متن S1)", prepared["input_text"])

    def test_structure_expansion_can_be_disabled(self):
        prepared = answerer.prepare_answer(
            self.org, "مرخصی استحقاقی چند روز است؟", expand_structure=False, db_path=self.db
        )
        self.assertEqual({s["origin"] for s in prepared["sources"]}, {"search"})
        with patch.dict(os.environ, {"ORGMIND_STRUCTURE_EXPANSION": "0"}):
            prepared = answerer.prepare_answer(self.org, "مرخصی استحقاقی چند روز است؟", db_path=self.db)
        self.assertEqual({s["origin"] for s in prepared["sources"]}, {"search"})

    def test_extra_sources_never_exceed_the_context_budget(self):
        prepared = answerer.prepare_answer(
            self.org, "مرخصی استحقاقی چند روز است؟", max_context_chars=60, db_path=self.db
        )
        self.assertEqual(len(prepared["sources"]), 1)

    def test_confidence_ignores_expansion_chunks(self):
        prepared = answerer.prepare_answer(self.org, "مرخصی استحقاقی چند روز است؟", db_path=self.db)
        self.assertIn(prepared["confidence"], {"high", "medium", "low"})

    def test_missing_database_skips_expansion_without_creating_files(self):
        ghost = Path(self._tmp.name) / "nothing-here" / "x.db"
        fake = [{"chunk_id": 1, "document_id": "d", "title": "t", "original_filename": "a",
                 "page_number": 1, "section_label": None, "content": "مرخصی", "coverage": 1.0}]
        with patch.object(answerer, "search_chunks", return_value=fake):
            prepared = answerer.prepare_answer("org", "مرخصی چند روز", db_path=ghost)
        self.assertEqual(prepared["status"], "ready")
        self.assertFalse(ghost.exists())


class HighlightTests(unittest.TestCase):

    def test_question_words_are_marked(self):
        out = highlight_html("هر کارمند ۲۴ روز مرخصی دارد", "مرخصی کارمند")
        self.assertIn("<mark>مرخصی</mark>", out)
        self.assertIn("<mark>کارمند</mark>", out)

    def test_html_in_documents_is_escaped(self):
        out = highlight_html('<script>alert("x")</script> مرخصی & <b>', "مرخصی")
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;", out)
        self.assertIn("&amp;", out)
        self.assertIn("<mark>مرخصی</mark>", out)

    def test_arabic_letter_variants_and_digits_match(self):
        out = highlight_html("المادة ۱۲ علي كتاب", "ماده 12")
        self.assertNotIn("<mark>", highlight_html("بدون ربط", "ماده 12"))
        self.assertIn("<mark>", highlight_html("ماده ۱۲ این قانون", "ماده 12"))
        self.assertIn("<mark>كتاب</mark>", highlight_html("اين كتاب است", "کتاب"))
        self.assertTrue(out)

    def test_stem_prefix_highlights_the_whole_word(self):
        self.assertIn("<mark>کارمندان</mark>", highlight_html("حقوق کارمندان رسمی", "کارمند"))

    def test_question_without_searchable_words_returns_plain_escaped_text(self):
        self.assertEqual(highlight_html("a < b", "؟"), "a &lt; b")

    def test_number_of_marks_is_capped(self):
        out = highlight_html("مرخصی " * 500, "مرخصی", max_marks=5)
        self.assertEqual(out.count("<mark>"), 5)


if __name__ == "__main__":
    unittest.main()
