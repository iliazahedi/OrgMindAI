import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from orgmind.compare import (
    compare_documents, compare_texts, comparison_to_markdown, diff_to_html, document_articles, word_diff,
)
from orgmind.database import (
    create_organization, find_similar_documents, get_document, get_version_chain,
    initialize_database, insert_document, list_documents, search_chunks,
)
from orgmind.facts import extract_document_facts, extract_facts_from_text, facts_to_csv
from orgmind.ingest import ingest_file


def _doc(org, doc_id, **extra):
    base = {"id": doc_id, "organization_id": org, "title": f"سند {doc_id}",
            "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
            "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1}
    base.update(extra)
    return base


def _chunk(index, text, label=None, page=1):
    return {"chunk_index": index, "page_number": page, "section_label": label,
            "content": text, "extraction_method": "text"}


class ReplacementTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.db = self.dir / "t.db"
        self.storage = self.dir / "storage"
        self.org = create_organization("سازمان", db_path=self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def _upload(self, name, text, **kw):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return ingest_file(organization_id=self.org, file_path=path, title=Path(name).stem,
                           original_filename=name, db_path=self.db, storage_dir=self.storage, **kw)

    def test_new_version_supersedes_the_old_one(self):
        v1 = self._upload("rules-1402.txt", "ماده 1 - مرخصی استحقاقی بیست روز است و همه کارمندان از آن بهره‌مندند.")
        v2 = self._upload("rules-1403.txt", "ماده 1 - مرخصی استحقاقی بیست و چهار روز است و همه کارمندان از آن بهره‌مندند.",
                          replaces_document_id=v1["document"]["id"])
        self.assertEqual(v2["status"], "indexed")
        self.assertEqual(v2["replaced_document_id"], v1["document"]["id"])
        self.assertEqual(v2["document"]["version"], 2)
        self.assertEqual(get_document(self.org, v1["document"]["id"], self.db)["legal_status"], "superseded")
        hits = search_chunks(self.org, "مرخصی استحقاقی", db_path=self.db)
        self.assertEqual({h["document_id"] for h in hits}, {v2["document"]["id"]})

    def test_version_chain_is_ordered_and_reachable_from_any_version(self):
        ids = []
        for n in (1, 2, 3):
            result = self._upload(f"v{n}.txt", f"ماده 1 - متن نسخهٔ شمارهٔ {n} با کلمات کافی برای ثبت در پایگاه داده.",
                                  replaces_document_id=ids[-1] if ids else None)
            ids.append(result["document"]["id"])
        for start in ids:
            chain = get_version_chain(self.org, start, self.db)
            self.assertEqual([d["id"] for d in chain], ids)
            self.assertEqual([d["version"] for d in chain], [1, 2, 3])
        self.assertEqual([d["legal_status"] for d in chain], ["superseded", "superseded", "active"])

    def test_unknown_previous_document_is_refused_and_nothing_is_stored(self):
        with self.assertRaises(ValueError):
            self._upload("x.txt", "ماده 1 - متن کافی برای ثبت در پایگاه داده و بررسی.", replaces_document_id="nope")
        self.assertEqual(list_documents(self.org, self.db), [])

    def test_cannot_replace_a_document_of_another_organization(self):
        other = create_organization("دیگر", db_path=self.db)
        path = self.dir / "o.txt"
        path.write_text("ماده 1 - متن کافی برای ثبت در پایگاه داده و بررسی.", encoding="utf-8")
        foreign = ingest_file(organization_id=other, file_path=path, db_path=self.db, storage_dir=self.storage)
        with self.assertRaises(ValueError):
            self._upload("mine.txt", "ماده 2 - متن دیگری که باید ثبت شود و ربطی ندارد.",
                         replaces_document_id=foreign["document"]["id"])
        self.assertEqual(get_document(other, foreign["document"]["id"], self.db)["legal_status"], "active")

    def test_duplicate_upload_does_not_supersede_anything(self):
        v1 = self._upload("a.txt", "ماده 1 - متن کافی برای ثبت در پایگاه داده و بررسی دوباره.")
        again = self._upload("b.txt", "ماده 1 - متن کافی برای ثبت در پایگاه داده و بررسی دوباره.",
                             replaces_document_id=v1["document"]["id"])
        self.assertEqual(again["status"], "duplicate")
        self.assertEqual(get_document(self.org, v1["document"]["id"], self.db)["legal_status"], "active")

    def test_similar_titles_are_suggested(self):
        insert_document(_doc(self.org, "a", title="آیین‌نامه استخدامی ۱۴۰۲"), [_chunk(0, "متن")], self.db)
        insert_document(_doc(self.org, "b", title="گزارش مالی سالانه"), [_chunk(0, "متن")], self.db)
        similar = find_similar_documents(self.org, "آیین‌نامه استخدامی ۱۴۰۳", db_path=self.db)
        self.assertEqual([s["id"] for s in similar], ["a"])
        self.assertEqual(find_similar_documents(self.org, "موضوع کاملاً متفاوت", db_path=self.db), [])


class CompareTests(unittest.TestCase):

    def test_word_diff_marks_changes(self):
        ops = word_diff("مرخصی بیست روز است", "مرخصی بیست و چهار روز است")
        self.assertIn(("insert", "و چهار"), ops)
        self.assertEqual(ops[0], ("equal", "مرخصی بیست"))

    def test_diff_html_escapes_text(self):
        html = diff_to_html([("equal", "a"), ("insert", "<script>x</script>"), ("delete", "b & c")])
        self.assertNotIn("<script>", html)
        self.assertIn("<ins>&lt;script&gt;x&lt;/script&gt;</ins>", html)
        self.assertIn("<del>b &amp; c</del>", html)

    def test_added_removed_modified_unchanged(self):
        old = {"ماده 1": "الف ب ج", "ماده 2": "متن ثابت", "ماده 3": "حذف می‌شود"}
        new = {"ماده 1": "الف ب د", "ماده 2": "متن   ثابت", "ماده 4": "تازه"}
        result = compare_texts(old, new)
        self.assertEqual(result["summary"], {"added": 1, "removed": 1, "modified": 1, "unchanged": 1})
        self.assertEqual(result["modified"][0]["label"], "ماده 1")
        self.assertEqual(result["added"][0]["label"], "ماده 4")
        self.assertEqual(result["removed"][0]["label"], "ماده 3")

    def test_whitespace_digit_and_letter_variants_are_not_changes(self):
        result = compare_texts({"ماده 1": "مدت ۲۴ روز كتاب"}, {"ماده 1": "مدت 24   روز کتاب"})
        self.assertEqual(result["summary"]["modified"], 0)

    def test_articles_are_sorted_numerically(self):
        result = compare_texts({}, {"ماده 10": "x", "ماده 2": "y", "ماده 2 مکرر": "z"})
        self.assertEqual([a["label"] for a in result["added"]], ["ماده 2", "ماده 2 مکرر", "ماده 10"])

    def test_documents_are_grouped_by_article_with_tabsare_merged(self):
        tmp = TemporaryDirectory()
        db = Path(tmp.name) / "t.db"
        initialize_database(db)
        org = create_organization("سازمان", db_path=db)
        insert_document(_doc(org, "d1"), [
            _chunk(0, "مقدمه سند", None),
            _chunk(1, "[ماده 5]\nمتن ماده", "ماده 5"),
            _chunk(2, "متن تبصره", "ماده 5، تبصره 1"),
            _chunk(3, "ماده شش", "فصل 2 › ماده 6"),
        ], db)
        articles = document_articles(org, "d1", db)
        self.assertEqual(list(articles), ["بدون شماره ماده", "ماده 5", "ماده 6"])
        self.assertEqual(articles["ماده 5"], "متن ماده\nمتن تبصره")      # «[ماده 5]» prefix removed, تبصره merged
        tmp.cleanup()

    def test_compare_documents_and_markdown_report(self):
        tmp = TemporaryDirectory()
        db = Path(tmp.name) / "t.db"
        initialize_database(db)
        org = create_organization("سازمان", db_path=db)
        insert_document(_doc(org, "old"), [_chunk(0, "مرخصی بیست روز است", "ماده 1"), _chunk(1, "حذف", "ماده 2")], db)
        insert_document(_doc(org, "new"), [_chunk(0, "مرخصی بیست و چهار روز است", "ماده 1"), _chunk(1, "تازه", "ماده 3")], db)
        result = compare_documents(org, "old", "new", db)
        self.assertEqual(result["summary"], {"added": 1, "removed": 1, "modified": 1, "unchanged": 0})
        report = comparison_to_markdown(result, "قدیم", "جدید")
        for part in ("مقایسهٔ «قدیم» و «جدید»", "**و چهار**", "ماده 3", "ماده 2"):
            self.assertIn(part, report)
        other = create_organization("دیگر", db_path=db)
        self.assertEqual(document_articles(other, "old", db), {})        # no cross-organization reads
        tmp.cleanup()


class FactsTests(unittest.TestCase):

    def facts(self, text):
        return extract_facts_from_text(text)

    def test_deadline_in_words_and_digits(self):
        f = self.facts("کارمند باید ظرف سه روز کاری گزارش دهد و ظرف ۱۰ روز پاسخ دهد.")
        self.assertEqual([(x["kind"], x["value"], x["unit"], x["qualifier"]) for x in f],
                         [("duration", 3.0, "روز", "کاری"), ("duration", 10.0, "روز", "")])
        self.assertTrue(all(x["modality"] == "obligation" for x in f))

    def test_compound_number_words(self):
        f = self.facts("حداکثر بیست و چهار ساعت مهلت دارد.")
        self.assertEqual((f[0]["value"], f[0]["unit"]), (24.0, "ساعت"))

    def test_money_scales_and_separators(self):
        f = self.facts("جریمه ۲ میلیون تومان و کمک ۵۰۰٬۰۰۰ ریال است.")
        self.assertEqual([(x["value"], x["unit"]) for x in f], [(2000000.0, "تومان"), (500000.0, "ریال")])

    def test_percent_and_date(self):
        f = self.facts("تأخیر ۲ درصد جریمه دارد. مصوب 1403/05/12 است.")
        self.assertEqual([(x["kind"], x["text"]) for x in f], [("percent", "2 درصد"), ("date", "1403/05/12")])

    def test_modality_prohibition_and_permission(self):
        self.assertEqual(self.facts("غیبت بیش از ۳ روز مجاز نیست.")[0]["modality"], "prohibition")
        self.assertEqual(self.facts("مدیر می‌تواند ۵ روز مرخصی بدهد.")[0]["modality"], "permission")
        self.assertEqual(self.facts("مرخصی ۵ روز است.")[0]["modality"], "")

    def test_money_is_not_also_reported_as_duration(self):
        f = self.facts("مبلغ ۲۴ هزار تومان پرداخت می‌شود.")
        self.assertEqual([x["kind"] for x in f], ["money"])

    def test_numbers_without_units_and_article_numbers_are_ignored(self):
        self.assertEqual(self.facts("ماده ۵ و تبصره ۲ و صفحه ۱۲ را ببین."), [])

    def test_long_context_is_shortened(self):
        f = self.facts("ظرف ۳ روز " + "کلمه " * 200)
        self.assertLessEqual(len(f[0]["context"]), 262)

    def test_document_facts_have_location_and_no_duplicates_from_overlap(self):
        tmp = TemporaryDirectory()
        db = Path(tmp.name) / "t.db"
        initialize_database(db)
        org = create_organization("سازمان", db_path=db)
        insert_document(_doc(org, "d1"), [
            _chunk(0, "کارمند باید ظرف ۳ روز گزارش دهد.", "ماده 4", page=2),
            _chunk(1, "کارمند باید ظرف ۳ روز گزارش دهد. جریمه ۲ درصد است.", "ماده 4", page=2),
        ], db)
        facts = extract_document_facts(org, "d1", db)
        self.assertEqual(sorted(f["kind"] for f in facts), ["duration", "percent"])
        self.assertTrue(all(f["section_label"] == "ماده 4" and f["page_number"] == 2 for f in facts))
        tmp.cleanup()

    def test_csv_has_bom_header_and_rows(self):
        facts = [{**self.facts("باید ظرف ۳ روز پاسخ دهد.")[0], "section_label": "ماده 1", "page_number": 4}]
        text = facts_to_csv(facts)
        self.assertTrue(text.startswith("\ufeff"))
        self.assertIn("مدت / مهلت", text)
        self.assertIn("الزام", text)
        self.assertIn("ماده 1", text)


if __name__ == "__main__":
    unittest.main()
