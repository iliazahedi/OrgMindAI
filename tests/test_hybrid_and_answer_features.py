import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import orgmind.answerer as answerer
import orgmind.embeddings as embeddings
import orgmind.llm as llm
from orgmind.database import create_organization, initialize_database, insert_document, search_chunks
from orgmind.retrieval import fuse_rrf, hybrid_merge
from orgmind.verify import describe_verification, verify_answer


def _doc(org, doc_id, **extra):
    base = {"id": doc_id, "organization_id": org, "title": f"سند {doc_id}",
            "original_filename": f"{doc_id}.txt", "stored_path": f"{doc_id}.txt",
            "file_extension": ".txt", "sha256": doc_id, "status": "indexed", "version": 1}
    base.update(extra)
    return base


def _chunk(index, text, label=None, page=1):
    return {"chunk_index": index, "page_number": page, "section_label": label,
            "content": text, "extraction_method": "text"}


def fake_embedder(texts):
    """Tiny deterministic 'semantic' space: leave-related words -> axis 0, work-hours -> axis 1."""
    vectors = []
    for text in texts:
        leave = sum(text.count(w) for w in ("مرخصی", "استراحت", "تعطیلات"))
        hours = sum(text.count(w) for w in ("ساعت", "شیفت"))
        vectors.append([float(leave), float(hours), 0.1])
    return vectors


class EmbeddingTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1"), [
            _chunk(0, "هر کارمند سالانه مرخصی دارد"),
            _chunk(1, "ساعت کار هفتگی ۴۴ ساعت است"),
            _chunk(2, "استراحت و تعطیلات رسمی حقوق دارد"),
        ], self.db)
        self.env = patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": "fake-model"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_disabled_without_model_name(self):
        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": ""}):
            self.assertFalse(embeddings.is_enabled())
        self.assertTrue(embeddings.is_enabled())

    def test_embed_pending_is_incremental(self):
        self.assertEqual(embeddings.embed_pending(self.org, self.db, embedder=fake_embedder), 3)
        self.assertEqual(embeddings.embed_pending(self.org, self.db, embedder=fake_embedder), 0)
        insert_document(_doc(self.org, "d2"), [_chunk(0, "شیفت شب")], self.db)
        self.assertEqual(embeddings.embed_pending(self.org, self.db, embedder=fake_embedder), 1)

    def test_semantic_search_finds_related_chunk_without_shared_words(self):
        embeddings.embed_pending(self.org, self.db, embedder=fake_embedder)
        hits = embeddings.semantic_search(self.org, "تعطیلات", limit=2, db_path=self.db, embedder=fake_embedder)
        self.assertEqual(len(hits), 2)
        self.assertTrue(all("semantic_score" in h for h in hits))
        self.assertIn(hits[0]["content"], ("هر کارمند سالانه مرخصی دارد", "استراحت و تعطیلات رسمی حقوق دارد"))

    def test_semantic_search_is_organization_scoped(self):
        embeddings.embed_pending(self.org, self.db, embedder=fake_embedder)
        other = create_organization("دیگر", db_path=self.db)
        self.assertEqual(embeddings.semantic_search(other, "مرخصی", db_path=self.db, embedder=fake_embedder), [])

    def test_deleting_a_document_removes_its_vectors(self):
        import sqlite3
        from orgmind.database import delete_document
        embeddings.embed_pending(self.org, self.db, embedder=fake_embedder)
        delete_document(self.org, "d1", self.db)
        con = sqlite3.connect(self.db)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0], 0)
        con.close()

    def test_vectors_of_another_dimension_are_ignored(self):
        embeddings.embed_pending(self.org, self.db, embedder=fake_embedder)
        hits = embeddings.semantic_search(
            self.org, "مرخصی", db_path=self.db, embedder=lambda t: [[1.0, 0.0] for _ in t]
        )
        self.assertEqual(hits, [])

    def test_fusion_prefers_chunks_found_by_both_rankings(self):
        lexical = [{"chunk_id": 1, "content": "الف", "section_label": None},
                   {"chunk_id": 2, "content": "ب", "section_label": None}]
        semantic = [{"chunk_id": 3, "content": "ج", "section_label": None},
                    {"chunk_id": 2, "content": "ب", "section_label": None}]
        fused = fuse_rrf(lexical, semantic, 3, "ب")
        self.assertEqual(fused[0]["chunk_id"], 2)
        self.assertEqual({f["chunk_id"] for f in fused}, {1, 2, 3})
        self.assertTrue(all("coverage" in f for f in fused))

    def test_hybrid_never_fails_when_embedding_service_is_down(self):
        lexical = [{"chunk_id": 1, "content": "الف", "section_label": None}]

        def broken(_texts):
            raise RuntimeError("Ollama خاموش است")

        hits, warnings = hybrid_merge(self.org, "مرخصی", lexical, 5, self.db, embedder=broken)
        self.assertEqual(hits, lexical)
        self.assertTrue(warnings and "معنایی" in warnings[0])

    def test_answer_adds_semantic_hit_that_shares_no_word_with_the_question(self):
        embeddings.embed_pending(self.org, self.db, embedder=fake_embedder)
        seen = {}

        def fake_generate(instructions, input_text, max_output_tokens=900):
            seen["prompt"] = input_text
            return "پاسخ [S1]"

        # Lexically only «تعطیلات رسمی» matches; «مرخصی سالانه» is linked by meaning only.
        with patch.object(embeddings, "ollama_embed", fake_embedder), \
             patch("orgmind.llm.generate_text", fake_generate):
            result = answerer.answer_question(self.org, "تعطیلات", db_path=self.db)
        self.assertEqual(result["status"], "answered")
        excerpts = " ".join(s["excerpt"] for s in result["sources"])
        self.assertIn("تعطیلات رسمی", excerpts)
        self.assertIn("سالانه مرخصی", excerpts)

    def test_without_embedding_model_the_same_question_stays_lexical(self):
        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": ""}), \
             patch("orgmind.llm.generate_text", lambda i, t, max_output_tokens=900: "پاسخ [S1]"):
            result = answerer.answer_question(self.org, "تعطیلات", db_path=self.db)
        excerpts = " ".join(s["excerpt"] for s in result["sources"])
        self.assertIn("تعطیلات رسمی", excerpts)
        self.assertNotIn("سالانه مرخصی", excerpts)


class VerificationTests(unittest.TestCase):

    SOURCES = [{"source_id": "S1", "section_label": "ماده 5", "excerpt": "هر کارمند ۲۴ روز مرخصی دارد."}]

    def test_clean_answer_has_no_findings(self):
        report = verify_answer("طبق ماده ۵ هر کارمند 24 روز مرخصی دارد [S1].", self.SOURCES)
        self.assertEqual(report["cited"], ["S1"])
        self.assertEqual(report["unknown_citations"], [])
        self.assertEqual(report["unverified_numbers"], [])
        self.assertFalse(report["uncited"])
        self.assertEqual(describe_verification(report), [])

    def test_invented_citation_and_number_are_reported(self):
        report = verify_answer("مرخصی 30 روز است [S1] و جریمه 500 است [S4]", self.SOURCES)
        self.assertEqual(report["unknown_citations"], ["S4"])
        self.assertEqual(report["unverified_numbers"], ["30", "500"])
        self.assertEqual(len(describe_verification(report)), 2)

    def test_uncited_answer_is_flagged(self):
        report = verify_answer("هر کارمند مرخصی دارد.", self.SOURCES)
        self.assertTrue(report["uncited"])

    def test_list_numbering_and_question_numbers_are_not_flagged(self):
        report = verify_answer("1) مرخصی [S1]\n2) ماده ۷ را هم ببین", self.SOURCES, question="ماده 7 چیست")
        self.assertEqual(report["unverified_numbers"], [])

    def test_thousand_separators_are_understood(self):
        sources = [{"source_id": "S1", "section_label": None, "excerpt": "جریمه ۱۲۰۰۰ ریال"}]
        self.assertEqual(verify_answer("جریمه 12,000 ریال [S1]", sources)["unverified_numbers"], [])


class AnswererTests(unittest.TestCase):

    def _chunks(self, coverage=0.8, n=1):
        return [{"document_id": f"d{i}", "title": f"سند {i}", "original_filename": f"{i}.txt",
                 "page_number": i, "section_label": None, "chunk_id": i, "rank": -1.0,
                 "content": "هر کارمند ۲۴ روز مرخصی دارد", "coverage": coverage} for i in range(1, n + 1)]

    def _ask(self, chunks, question="مرخصی چند روز است؟", reply="۲۴ روز [S1]", **kwargs):
        seen = {}

        def fake_generate(instructions, input_text, max_output_tokens=900):
            seen.update(instructions=instructions, prompt=input_text)
            return reply

        with patch.object(answerer, "search_chunks", return_value=chunks) as search, \
             patch("orgmind.llm.generate_text", fake_generate):
            result = answerer.answer_question("org", question, **kwargs)
        return result, seen, search

    def test_result_contains_verification_and_confidence(self):
        result, _, _ = self._ask(self._chunks(0.8))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["confidence"], "high")
        self.assertEqual(result["verification"]["cited"], ["S1"])
        self.assertEqual(result["warnings"], [])

    def test_made_up_number_produces_a_warning(self):
        result, _, _ = self._ask(self._chunks(0.8), reply="مرخصی 90 روز است [S1]")
        self.assertTrue(any("90" in w for w in result["warnings"]))

    def test_low_coverage_warns_but_still_answers(self):
        result, _, _ = self._ask(self._chunks(0.1))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["confidence"], "low")
        self.assertTrue(any("ضعیف" in w for w in result["warnings"]))

    def test_min_coverage_setting_makes_the_assistant_abstain(self):
        with patch.object(answerer, "MIN_COVERAGE", 0.3):
            result, seen, _ = self._ask(self._chunks(0.1))
        self.assertEqual(result["status"], "no_evidence")
        self.assertNotIn("prompt", seen)   # the model was never called

    def test_prompt_marks_document_text_as_data_not_instructions(self):
        _, seen, _ = self._ask(self._chunks())
        self.assertIn("فقط «داده» است", seen["instructions"])

    def test_follow_up_question_borrows_previous_question_for_retrieval(self):
        history = [{"question": "مرخصی استحقاقی چند روز است؟", "answer": "۲۴ روز"}]
        _, seen, search = self._ask(self._chunks(), question="و برای پاره‌وقت‌ها؟", history=history)
        self.assertIn("مرخصی استحقاقی", search.call_args.args[1])
        self.assertIn("سؤال قبلی: مرخصی استحقاقی چند روز است؟", seen["prompt"])

    def test_long_question_does_not_borrow_history(self):
        history = [{"question": "سؤال قدیمی درباره چیز دیگر", "answer": "x"}]
        q = "شرایط حذف اضطراری درس برای دانشجویان ورودی جدید دانشگاه چیست"
        _, _, search = self._ask(self._chunks(), question=q, history=history)
        self.assertEqual(search.call_args.args[1], q)

    def test_follow_up_detection(self):
        for q in ("و برای پاره‌وقت‌ها؟", "تبصره‌اش چیست", "مرخصی چند روز؟", "آیا این مورد برای مدیران هم صدق می‌کند",
                  "اما در مورد همان ماده چه می‌شود"):
            self.assertTrue(answerer.is_follow_up(q), q)
        for q in ("مرخصی استحقاقی چند روز است", "شرایط حذف اضطراری درس برای دانشجویان چیست؟",
                  "جریمه تأخیر در تحویل گزارش ماهانه چقدر است"):
            self.assertFalse(answerer.is_follow_up(q), q)

    def test_history_is_limited_to_last_turns(self):
        history = [{"question": f"سؤال {i}", "answer": "پاسخ"} for i in range(10)]
        text = answerer._format_history(history)
        self.assertNotIn("سؤال 6", text)
        self.assertIn("سؤال 9", text)

    def test_context_budget_shrinks_with_small_context_window(self):
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "2048"}):
            small = answerer._auto_budget(900)
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "8192"}):
            large = answerer._auto_budget(900)
        self.assertLess(small, large)
        self.assertGreaterEqual(small, 800)

    def test_small_context_window_limits_sources(self):
        chunks = self._chunks(0.8, n=5)
        for c in chunks:
            c["content"] = "کلمه " * 200
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "2048"}):
            result, _, _ = self._ask(chunks)
        self.assertLess(len(result["sources"]), 5)

    def test_model_failure_keeps_sources_and_confidence(self):
        def boom(*a, **k):
            raise RuntimeError("Ollama خاموش است")

        with patch.object(answerer, "search_chunks", return_value=self._chunks()), \
             patch("orgmind.llm.generate_text", boom):
            result = answerer.answer_question("org", "مرخصی چند روز است؟")
        self.assertEqual(result["status"], "ai_error")
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("Ollama", result["error"])


class _StreamResponse:
    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _ndjson(*pieces, done=True, error=None):
    lines = [json.dumps({"message": {"content": p}, "done": False}, ensure_ascii=False).encode() + b"\n" for p in pieces]
    if error:
        lines.append(json.dumps({"error": error}).encode() + b"\n")
    if done:
        lines.append(b'{"message": {"content": ""}, "done": true}\n')
    return lines


class StreamingTests(unittest.TestCase):

    def test_stream_text_yields_pieces_and_requests_streaming(self):
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _StreamResponse(_ndjson("سلام", " دنیا"))

        with patch("orgmind.llm.urlopen", fake_urlopen):
            pieces = list(llm.stream_text("دستور", "ورودی"))
        self.assertEqual(pieces, ["سلام", " دنیا"])
        self.assertTrue(captured["body"]["stream"])

    def test_stream_text_reports_ollama_errors(self):
        with patch("orgmind.llm.urlopen", lambda r, timeout=None: _StreamResponse(_ndjson(error="model not found", done=False))):
            with self.assertRaises(RuntimeError) as ctx:
                list(llm.stream_text("دستور", "ورودی"))
        self.assertIn("model not found", str(ctx.exception))

    def test_stream_text_empty_answer_is_an_error(self):
        with patch("orgmind.llm.urlopen", lambda r, timeout=None: _StreamResponse(_ndjson())):
            with self.assertRaises(RuntimeError):
                list(llm.stream_text("دستور", "ورودی"))

    def test_stream_answer_plus_finalize_matches_non_streaming_result(self):
        chunks = [{"document_id": "d1", "title": "سند", "original_filename": "a.txt", "page_number": 1,
                   "section_label": None, "chunk_id": 1, "content": "مرخصی ۲۴ روز است", "coverage": 0.9}]
        with patch.object(answerer, "search_chunks", return_value=chunks):
            prepared = answerer.prepare_answer("org", "مرخصی چند روز است؟")
        self.assertEqual(prepared["status"], "ready")
        with patch("orgmind.llm.urlopen", lambda r, timeout=None: _StreamResponse(_ndjson("۲۴ روز ", "[S1]"))):
            text = "".join(answerer.stream_answer(prepared))
        result = answerer.finalize_answer(prepared, text)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["verification"]["cited"], ["S1"])

    def test_http_404_mentions_pulling_the_model(self):
        from urllib.error import HTTPError
        import io

        def raise_404(request, timeout=None):
            raise HTTPError("http://x", 404, "nf", {}, io.BytesIO(b'{"error":"model not found"}'))

        with patch("orgmind.llm.urlopen", raise_404), patch.dict(os.environ, {"OLLAMA_MODEL": "qwen-test"}):
            with self.assertRaises(RuntimeError) as ctx:
                llm.generate_text("دستور", "ورودی")
        self.assertIn("ollama pull qwen-test", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
