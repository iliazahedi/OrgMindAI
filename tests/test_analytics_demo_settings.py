import logging
import os
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import URLError

from orgmind import analytics, demo, logging_setup, settings
from orgmind.analytics import log_qa
from orgmind.database import (
    create_organization, database_connection, get_document, initialize_database, list_documents, search_chunks,
)
from orgmind.preflight import run_preflight


def answered(doc_ids=("d1",), confidence="high", cited=("S1",), warnings=()):
    return {"status": "answered", "confidence": confidence, "warnings": list(warnings),
            "sources": [{"source_id": f"S{i}", "document_id": d} for i, d in enumerate(doc_ids, 1)],
            "verification": {"cited": list(cited)}}


class AnalyticsTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        with database_connection(self.db) as con:
            for doc_id, title in (("d1", "آیین‌نامه الف"), ("d2", "آیین‌نامه ب")):
                con.execute(
                    "INSERT INTO documents(id, organization_id, title, original_filename, stored_path, file_extension, "
                    "sha256, status, version, uploaded_at) VALUES (?, ?, ?, 'a', 'a', '.txt', ?, 'indexed', 1, '2026-01-01')",
                    (doc_id, self.org, title, doc_id))

    def tearDown(self):
        self._tmp.cleanup()

    def log(self, question, result, **kw):
        log_qa(self.org, question, result, db_path=self.db, **kw)

    def test_summary_rates_and_latency(self):
        self.log("مرخصی چند روز است", answered(), username="sara", latency_ms=2000)
        self.log("حذف اضطراری چیست", answered(), username="ali", latency_ms=4000)
        self.log("سؤال کش‌شده", answered(), username="sara", cached=True, latency_ms=5)
        self.log("چیزی که نیست", {"status": "no_evidence", "sources": []}, username="sara")
        self.log("مدل خاموش بود", {"status": "ai_error", "sources": []}, username="ali")
        self.log("ab", {"status": "invalid_question", "sources": []})
        s = analytics.summary(self.org, 30, self.db)
        self.assertEqual((s["total"], s["answered"], s["no_evidence"], s["ai_error"]), (5, 3, 1, 1))
        self.assertAlmostEqual(s["answer_rate"], 0.6)
        self.assertEqual((s["cached"], s["users"]), (1, 2))
        self.assertAlmostEqual(s["cached_share"], 0.2)
        self.assertEqual(s["avg_latency_ms"], 3000)             # cached answers do not make the model look fast

    def test_empty_organization_has_no_division_by_zero(self):
        s = analytics.summary(self.org, 30, self.db)
        self.assertEqual(s["total"], 0)
        self.assertIsNone(s["answer_rate"])
        self.assertIsNone(s["avg_latency_ms"])

    def test_low_confidence_and_warnings_are_counted(self):
        self.log("سؤال اول", answered(confidence="low"))
        self.log("سؤال دوم", answered(warnings=["عدد ساختگی"]))
        s = analytics.summary(self.org, 30, self.db)
        self.assertEqual((s["low_confidence"], s["with_warnings"]), (1, 1))

    def test_feedback_is_included(self):
        from orgmind.audit import save_feedback
        save_feedback(self.org, "q", "a", 1, db_path=self.db)
        save_feedback(self.org, "q", "a", -1, db_path=self.db)
        save_feedback(self.org, "q", "a", -1, db_path=self.db)
        s = analytics.summary(self.org, 30, self.db)
        self.assertEqual((s["feedback_good"], s["feedback_bad"]), (1, 2))

    def test_daily_counts_fill_empty_days(self):
        self.log("سؤال یک", answered())
        self.log("سؤال دو", {"status": "no_evidence", "sources": []})
        rows = analytics.daily_counts(self.org, 7, self.db)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[-1]["date"], datetime.now(timezone.utc).date().isoformat())
        self.assertEqual((rows[-1]["total"], rows[-1]["answered"], rows[-1]["unanswered"]), (2, 1, 1))
        self.assertEqual(sum(r["total"] for r in rows[:-1]), 0)

    def test_old_entries_are_outside_the_window(self):
        self.log("سؤال قدیمی", answered())
        old = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat(timespec="seconds")
        with database_connection(self.db) as con:
            con.execute("UPDATE qa_log SET ts = ?", (old,))
        self.assertEqual(analytics.summary(self.org, 30, self.db)["total"], 0)
        self.assertEqual(analytics.summary(self.org, 60, self.db)["total"], 1)

    def test_top_documents_prefer_cited_documents(self):
        self.log("سؤال یک", answered(doc_ids=("d1", "d2"), cited=("S2",)))       # only d2 was cited
        self.log("سؤال دو", answered(doc_ids=("d2",), cited=("S1",)))
        self.log("سؤال سه", answered(doc_ids=("d1",), cited=()))                  # nothing cited -> all sources
        top = analytics.top_documents(self.org, 30, 5, self.db)
        self.assertEqual([(t["title"], t["count"]) for t in top], [("آیین‌نامه ب", 2), ("آیین‌نامه الف", 1)])

    def test_unanswered_questions_do_not_count_as_document_use(self):
        self.log("چیزی نیست", {"status": "no_evidence", "sources": []})
        self.assertEqual(analytics.top_documents(self.org, 30, 5, self.db), [])

    def test_knowledge_gaps_group_equivalent_wordings(self):
        self.log("نرخ حق ماموریت چقدر است؟", {"status": "no_evidence", "sources": []})
        self.log("نرخ حق ماموریت چقدر است", {"status": "no_evidence", "sources": []})
        self.log("نرخ  حق ماموریت چقدر است!", {"status": "no_evidence", "sources": []})
        self.log("سؤال کم‌اطمینان", answered(confidence="low"))
        self.log("سؤال خوب", answered())
        gaps = analytics.knowledge_gaps(self.org, 30, 10, self.db)
        self.assertEqual([(g["count"], g["kinds"]) for g in gaps], [(3, "پیدا نشد"), (1, "شواهد ضعیف")])
        self.assertEqual(len(gaps), 2)                                            # the good answer is not a gap

    def test_popular_questions_only_use_good_answers(self):
        for _ in range(3):
            self.log("مرخصی چند روز است؟", answered())
        self.log("حذف اضطراری", answered())
        self.log("سؤال ضعیف", answered(confidence="low"))
        self.log("چیزی نیست", {"status": "no_evidence", "sources": []})
        self.assertEqual(analytics.popular_questions(self.org, 5, db_path=self.db), ["مرخصی چند روز است؟", "حذف اضطراری"])

    def test_organizations_are_isolated(self):
        other = create_organization("دیگر", db_path=self.db)
        self.log("سؤال", answered())
        self.assertEqual(analytics.summary(other, 30, self.db)["total"], 0)
        self.assertEqual(analytics.knowledge_gaps(other, 30, 10, self.db), [])

    def test_csv_export_has_bom_and_rows(self):
        self.log("مرخصی چند روز است؟", answered(), username="sara", latency_ms=1234, channel="api")
        text = analytics.qa_to_csv(self.org, 30, self.db)
        self.assertTrue(text.startswith("\ufeff"))
        for part in ("مرخصی چند روز است؟", "sara", "api", "answered", "1234"):
            self.assertIn(part, text)

    def test_long_questions_are_truncated_and_logging_never_raises(self):
        self.log("الف " * 1000, answered())
        self.assertLessEqual(len(analytics.recent_questions(self.org, 1, self.db)[0]["question"]), analytics.MAX_QUESTION_CHARS)
        log_qa(self.org, "q", None, db_path=self.db)               # a broken result must not raise


class DemoTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        self.storage = Path(self._tmp.name) / "storage"

    def tearDown(self):
        self._tmp.cleanup()

    def test_loading_creates_documents_with_versions_and_statuses(self):
        result = demo.load_demo(self.db, self.storage)
        self.assertEqual((result["created"], result["skipped"], result["total_documents"]), (5, 0, 5))
        docs = {d["title"]: d for d in list_documents(result["organization_id"], self.db)}
        self.assertEqual(docs["آیین‌نامه آموزشی دانشگاه نمونه ۱۴۰۲"]["legal_status"], "superseded")
        self.assertEqual(docs["آیین‌نامه آموزشی دانشگاه نمونه ۱۴۰۳"]["version"], 2)
        self.assertEqual(docs["آیین‌نامه آموزشی دانشگاه نمونه ۱۴۰۳"]["replaces_id"],
                         docs["آیین‌نامه آموزشی دانشگاه نمونه ۱۴۰۲"]["id"])
        self.assertEqual(docs["دستورالعمل ایمنی کارگاه‌ها"]["legal_status"], "draft")
        self.assertEqual(docs["بخشنامه مرخصی کارکنان ۱۳۹۸"]["legal_status"], "repealed")
        self.assertTrue(all(d["status"] == "indexed" and d["chunk_count"] > 0 for d in docs.values()))
        self.assertTrue(all("خیالی" in (d["notes"] or "") for d in docs.values()))      # clearly labeled fictional

    def test_loading_twice_does_not_duplicate_anything(self):
        first = demo.load_demo(self.db, self.storage)
        second = demo.load_demo(self.db, self.storage)
        self.assertEqual(second["organization_id"], first["organization_id"])
        self.assertEqual((second["created"], second["skipped"], second["total_documents"]), (0, 5, 5))
        self.assertEqual(second["documents"], first["documents"])

    def test_every_suggested_question_finds_its_answer(self):
        org = demo.load_demo(self.db, self.storage)["organization_id"]
        expected = {
            "مرخصی استحقاقی": "۲۴ روز", "تعداد واحد": "۲۲", "حذف اضطراری": "دوازدهم",
            "ماده ۵": "۲۴ روز", "جریمه": "۲ درصد", "غیبت غیرموجه": "۵ روز متوالی",
        }
        for question in demo.SUGGESTED_QUESTIONS:
            hits = search_chunks(org, question, limit=5, db_path=self.db)
            text = " ".join(h["content"] for h in hits)
            key = next(k for k in expected if k in question)
            self.assertIn(expected[key], text, question)

    def test_the_absence_question_shows_the_cited_article(self):
        """The demo script promises that this question pulls in the article cited by the answer's article."""
        from orgmind import answerer
        org = demo.load_demo(self.db, self.storage)["organization_id"]
        prepared = answerer.prepare_answer(org, "غیبت غیرموجه کارمند چه پیامدی دارد؟", db_path=self.db)
        first, reference = prepared["sources"][0], [s for s in prepared["sources"] if s["origin"] == "reference"]
        self.assertEqual(first["section_label"].split("›")[-1].strip(), "ماده 8")
        self.assertEqual(len(reference), 1)
        self.assertTrue(reference[0]["section_label"].endswith("ماده 10"))
        self.assertEqual(reference[0]["note"], "مادهٔ ارجاع‌شده در متن S1")

    def test_the_other_demo_questions_hit_the_promised_articles_first(self):
        from orgmind import answerer
        org = demo.load_demo(self.db, self.storage)["organization_id"]
        promised = {0: ("آیین‌نامه استخدامی", "ماده 5"), 1: ("۱۴۰۳", "ماده 2"), 2: ("۱۴۰۳", "ماده 4"),
                    3: ("آیین‌نامه استخدامی", "ماده 5"), 4: ("آیین‌نامه استخدامی", "ماده 9")}
        for index, (title_part, label) in promised.items():
            question = demo.SUGGESTED_QUESTIONS[index]
            prepared = answerer.prepare_answer(org, question, db_path=self.db)
            first = prepared["sources"][0]
            self.assertIn(title_part, first["title"], question)
            self.assertTrue(first["section_label"].endswith(label), (question, first["section_label"]))
            self.assertNotIn("۱۳۹۸", " ".join(s["title"] for s in prepared["sources"]), question)

    def test_repealed_circular_is_not_used_by_default_but_can_be(self):
        org = demo.load_demo(self.db, self.storage)["organization_id"]
        default = " ".join(h["title"] for h in search_chunks(org, "مرخصی استحقاقی ۲۰ روز", db_path=self.db))
        self.assertNotIn("۱۳۹۸", default)
        everything = " ".join(h["title"] for h in search_chunks(org, "مرخصی استحقاقی ۲۰ روز", db_path=self.db, include_inactive=True))
        self.assertIn("۱۳۹۸", everything)

    def test_demo_versions_differ_in_the_expected_articles(self):
        from orgmind.compare import compare_documents
        result = demo.load_demo(self.db, self.storage)
        diff = compare_documents(result["organization_id"], result["documents"]["edu1402"], result["documents"]["edu1403"], self.db)
        changed = {m["label"] for m in diff["modified"]}
        self.assertTrue({"ماده 2", "ماده 4", "ماده 5", "ماده 9"} <= changed, changed)
        self.assertEqual([a["label"] for a in diff["added"]], [])                      # article 10 exists in both, with new text
        self.assertIn("ماده 10", changed)

    def test_demo_organization_is_found_by_name(self):
        self.assertIsNone(demo.find_demo_organization(self.db))
        org = demo.load_demo(self.db, self.storage)["organization_id"]
        self.assertEqual(demo.find_demo_organization(self.db)["id"], org)
        self.assertIsNone(get_document(org, "missing", self.db))


class SettingsTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.env = Path(self._tmp.name) / ".env"

    def tearDown(self):
        self._tmp.cleanup()

    def test_validation(self):
        self.assertEqual(settings.validate("OLLAMA_NUM_CTX", " 8192 "), "8192")
        self.assertEqual(settings.validate("ORGMIND_QUERY_EXPANSION", "خاموش"), "0")
        self.assertEqual(settings.validate("ORGMIND_QUERY_EXPANSION", "True"), "1")
        self.assertEqual(settings.validate("OLLAMA_MODEL", "qwen3:8b"), "qwen3:8b")
        self.assertEqual(settings.validate("ORGMIND_EMBED_MODEL", ""), "")
        self.assertEqual(settings.validate("ORGMIND_MIN_COVERAGE", "0.2"), "0.2")
        for key, bad in (("OLLAMA_NUM_CTX", "10"), ("OLLAMA_NUM_CTX", "abc"), ("ORGMIND_MIN_COVERAGE", "2"),
                         ("OLLAMA_MODEL", ""), ("OLLAMA_MODEL", "a b"), ("OLLAMA_MODEL", "x\nY=1"),
                         ("ORGMIND_QUERY_EXPANSION", "maybe"), ("ORGMIND_OCR_WORKERS", "99")):
            with self.assertRaises(settings.SettingsError, msg=(key, bad)):
                settings.validate(key, bad)

    def test_security_sensitive_keys_cannot_be_changed(self):
        for key in ("ORGMIND_DATA_DIR", "ORGMIND_REQUIRE_LOGIN", "OLLAMA_BASE_URL", "PATH", "TESSERACT_CMD"):
            with self.assertRaises(settings.SettingsError):
                settings.validate(key, "x")

    def test_update_preserves_comments_and_other_lines(self):
        self.env.write_text("# مدل\nOLLAMA_MODEL=old\nOLLAMA_BASE_URL=http://127.0.0.1:11434\n\n# ORGMIND_EMBED_MODEL=bge-m3\n"
                            "# توضیح\n# ORGMIND_OCR_WORKERS=1\n", encoding="utf-8")
        changed = settings.update_env(self.env, {"OLLAMA_MODEL": "qwen3:8b", "ORGMIND_EMBED_MODEL": "bge-m3",
                                                 "ORGMIND_OCR_WORKERS": 3, "OLLAMA_NUM_CTX": 8192})
        self.assertEqual(set(changed), {"OLLAMA_MODEL", "ORGMIND_EMBED_MODEL", "ORGMIND_OCR_WORKERS", "OLLAMA_NUM_CTX"})
        text = self.env.read_text(encoding="utf-8")
        self.assertIn("# مدل\n", text)
        self.assertIn("OLLAMA_BASE_URL=http://127.0.0.1:11434", text)
        self.assertIn("# ORGMIND_EMBED_MODEL=bge-m3\nORGMIND_EMBED_MODEL=bge-m3", text)      # template activated right below
        self.assertEqual(settings.read_env(self.env), {
            "OLLAMA_MODEL": "qwen3:8b", "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "ORGMIND_EMBED_MODEL": "bge-m3",
            "ORGMIND_OCR_WORKERS": "3", "OLLAMA_NUM_CTX": "8192"})
        self.assertEqual(self.env.with_name(".env.bak").read_text(encoding="utf-8").splitlines()[1], "OLLAMA_MODEL=old")

    def test_no_change_means_no_write_and_no_backup(self):
        self.env.write_text("OLLAMA_MODEL=qwen3:8b\n", encoding="utf-8")
        self.assertEqual(settings.update_env(self.env, {"OLLAMA_MODEL": "qwen3:8b"}), [])
        self.assertFalse(self.env.with_name(".env.bak").exists())

    def test_invalid_value_changes_nothing(self):
        self.env.write_text("OLLAMA_MODEL=keep\n", encoding="utf-8")
        with self.assertRaises(settings.SettingsError):
            settings.update_env(self.env, {"OLLAMA_MODEL": "new", "OLLAMA_NUM_CTX": "1"})
        self.assertEqual(self.env.read_text(encoding="utf-8"), "OLLAMA_MODEL=keep\n")

    def test_missing_file_is_created_and_duplicates_collapse(self):
        settings.update_env(self.env, {"OLLAMA_MODEL": "qwen3:8b"})
        self.assertEqual(self.env.read_text(encoding="utf-8"), "OLLAMA_MODEL=qwen3:8b\n")
        self.env.write_text("OLLAMA_MODEL=a\nOLLAMA_MODEL=b\n", encoding="utf-8")
        settings.update_env(self.env, {"OLLAMA_MODEL": "c"})
        self.assertEqual(self.env.read_text(encoding="utf-8").count("OLLAMA_MODEL="), 1)

    def test_apply_to_process_reports_restart_needed(self):
        with patch.dict(os.environ, {}, clear=False):
            restart = settings.apply_to_process({"OLLAMA_MODEL": "m1", "ORGMIND_OCR_WORKERS": 2})
            self.assertEqual(os.environ["OLLAMA_MODEL"], "m1")
            self.assertEqual(restart, ["ORGMIND_OCR_WORKERS"])
            settings.apply_to_process({"ORGMIND_EMBED_MODEL": ""})
            self.assertNotIn("ORGMIND_EMBED_MODEL", os.environ)

    def test_current_values_fall_back_to_defaults(self):
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "8192"}):
            values = settings.current_values()
        self.assertEqual(values["OLLAMA_NUM_CTX"], "8192")
        self.assertEqual(values["ORGMIND_CACHE_TTL_HOURS"], os.getenv("ORGMIND_CACHE_TTL_HOURS", "168"))

    def test_installed_models(self):
        class Resp:
            def __init__(self, payload):
                self.payload = payload
            def read(self):
                import json
                return json.dumps(self.payload).encode()
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        with patch("orgmind.settings.urlopen", return_value=Resp({"models": [{"name": "b:1"}, {"name": "a:2"}]})):
            self.assertEqual(settings.installed_models(), ["a:2", "b:1"])
        with patch("orgmind.settings.urlopen", side_effect=URLError("down")):
            self.assertEqual(settings.installed_models(), [])


class LoggingTests(unittest.TestCase):

    def test_log_file_is_written_utf8_and_setup_is_idempotent(self):
        with TemporaryDirectory() as tmp:
            logger = logging_setup.setup_logging(tmp)
            logging_setup.setup_logging(tmp)
            self.assertEqual(len(logger.handlers), 1)
            logger.info("پرسش پردازش شد")
            try:
                raise ValueError("خطای آزمایشی")
            except ValueError:
                logger.exception("ناموفق")
            lines = logging_setup.tail(50, tmp)
            self.assertTrue(any("پرسش پردازش شد" in line for line in lines))
            self.assertTrue(any("ValueError: خطای آزمایشی" in line for line in lines))
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()

    def test_tail_of_missing_log_is_empty_and_limited(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(logging_setup.tail(10, tmp), [])
            path = logging_setup.log_path(tmp)
            path.parent.mkdir(parents=True)
            path.write_text("\n".join(f"line {i}" for i in range(500)), encoding="utf-8")
            self.assertEqual(logging_setup.tail(3, tmp), ["line 497", "line 498", "line 499"])
        logging.getLogger("orgmind").handlers.clear()


class PreflightTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        self.storage = Path(self._tmp.name) / "storage"
        self.healthy = [{"name": "Ollama", "ok": True, "detail": "ok"}, {"name": "مدل زبانی", "ok": True, "detail": "نصب است"}]

    def tearDown(self):
        self._tmp.cleanup()

    def run_it(self, ask, checks=None, **kw):
        with patch("orgmind.preflight.check_ollama", return_value=checks or self.healthy):
            return run_preflight(db_path=self.db, storage_dir=self.storage, ask=ask, **kw)

    def test_everything_ready(self):
        steps = self.run_it(lambda org, q, **kw: answered())
        self.assertEqual([s["name"] for s in steps], ["Ollama و مدل‌ها", "پایگاه داده و دیسک", "داده نمونه", "پرسش و پاسخ واقعی", "سرعت پاسخ"])
        self.assertTrue(all(s["ok"] for s in steps), steps)

    def test_stops_early_when_the_model_is_unreachable(self):
        calls = []
        steps = self.run_it(lambda *a, **k: calls.append(1), checks=[{"name": "Ollama", "ok": False, "detail": "وصل نشد"}])
        self.assertEqual(len(steps), 1)
        self.assertFalse(steps[0]["ok"])
        self.assertEqual(calls, [])

    def test_unanswered_or_uncited_answers_fail_the_check(self):
        steps = self.run_it(lambda org, q, **kw: {"status": "ai_error", "error": "timeout", "sources": []})
        self.assertFalse(steps[3]["ok"])
        self.assertIn("timeout", steps[3]["detail"])
        steps = self.run_it(lambda org, q, **kw: answered(cited=()))
        self.assertFalse(steps[3]["ok"])
        steps = self.run_it(lambda org, q, **kw: {**answered(), "verification": {"cited": ["S1", "S9"], "unknown_citations": ["S9"]}})
        self.assertFalse(steps[3]["ok"])

    def test_slow_answers_are_flagged(self):
        steps = self.run_it(lambda org, q, **kw: answered(), slow_seconds=-1)
        self.assertFalse(steps[-1]["ok"])
        self.assertIn("کند", steps[-1]["detail"])


if __name__ == "__main__":
    unittest.main()
