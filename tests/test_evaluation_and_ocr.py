import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from orgmind import extractors
from orgmind.database import create_organization, initialize_database, insert_document
from orgmind.evaluation import build_retrievers, evaluate_questions, make_known_item_questions, matches


def _doc(org, doc_id, title):
    return {"id": doc_id, "organization_id": org, "title": title, "original_filename": f"{doc_id}.txt",
            "stored_path": f"{doc_id}.txt", "file_extension": ".txt", "sha256": doc_id,
            "status": "indexed", "version": 1}


def _chunk(i, text, label=None, page=1):
    return {"chunk_index": i, "page_number": page, "section_label": label, "content": text, "extraction_method": "text"}


class EvaluationTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)
        insert_document(_doc(self.org, "d1", "آیین‌نامه استخدامی"), [
            _chunk(0, "کارمندان رسمی هر سال بیست و چهار روز مرخصی استحقاقی دارند و مرخصی قابل ذخیره است.", "ماده 5", 1),
            _chunk(1, "ساعت کار هفتگی چهل و چهار ساعت است و اضافه کاری با مجوز مدیر انجام می‌شود.", "ماده 6", 2),
            _chunk(2, "جریمه تأخیر در تحویل گزارش ماهانه دو درصد حقوق است و از حقوق ماه بعد کسر می‌شود.", "ماده 7", 3),
        ], self.db)
        insert_document(_doc(self.org, "d2", "دستورالعمل ایمنی"), [
            _chunk(0, "استفاده از کلاه ایمنی در کارگاه الزامی است و بازرس ایمنی نظارت می‌کند.", None, 1),
        ], self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_matches_checks_every_given_key(self):
        chunk = {"title": "آیین‌نامه استخدامی", "page_number": 2, "section_label": "ماده 6", "content": "ساعت ۴۴"}
        self.assertTrue(matches(chunk, {"title_contains": "استخدامی", "page": [1, 2], "section_contains": "ماده 6", "text_contains": "ساعت 44"}))
        self.assertFalse(matches(chunk, {"title_contains": "استخدامی", "page": 3}))
        self.assertTrue(matches(chunk, {}))

    def test_metrics_for_a_scripted_retriever(self):
        questions = [{"question": "الف", "expect": {"text_contains": "x"}},
                     {"question": "ب", "expect": {"text_contains": "x"}},
                     {"question": "ج", "expect": {"text_contains": "x"}}]
        pages = {"الف": [{"title": "t", "content": "x"}],
                 "ب": [{"title": "t", "content": "no"}, {"title": "t", "content": "no"}, {"title": "t", "content": "x"}],
                 "ج": [{"title": "t", "content": "no"}]}
        metrics = evaluate_questions(questions, lambda q: pages[q], k=5)
        self.assertEqual(metrics["questions"], 3)
        self.assertAlmostEqual(metrics["hit@1"], 1 / 3)
        self.assertAlmostEqual(metrics["hit@3"], 2 / 3)
        self.assertAlmostEqual(metrics["mrr"], (1 + 1 / 3 + 0) / 3)
        self.assertEqual([d["rank"] for d in metrics["details"]], [1, 3, None])

    def test_empty_question_set_does_not_divide_by_zero(self):
        self.assertEqual(evaluate_questions([], lambda q: [], 5)["questions"], 0)

    def test_stemming_beats_exact_matching_on_inflected_questions(self):
        questions = [{"question": "کارمند", "expect": {"section_contains": "ماده 5"}},
                     {"question": "گزارش ماهانه", "expect": {"section_contains": "ماده 7"}}]
        retrievers = build_retrievers(self.org, k=5, db_path=self.db)
        exact = evaluate_questions(questions, retrievers["exact"], 5)
        stem = evaluate_questions(questions, retrievers["stem"], 5)
        self.assertEqual(exact["hit@5"], 0.5)      # «کارمند» ≠ «کارمندان»
        self.assertEqual(stem["hit@5"], 1.0)

    def test_hybrid_strategy_exists_only_with_an_embedding_model(self):
        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": ""}):
            self.assertEqual(set(build_retrievers(self.org, db_path=self.db)), {"exact", "stem", "structure"})
        with patch.dict(os.environ, {"ORGMIND_EMBED_MODEL": "m"}):
            retrievers = build_retrievers(self.org, db_path=self.db, embedder=lambda texts: [[1.0, 0.0]] * len(texts))
        self.assertIn("hybrid", retrievers)

    def test_structure_strategy_returns_the_named_article(self):
        retrievers = build_retrievers(self.org, k=5, db_path=self.db)
        results = retrievers["structure"]("ماده ۷ چه می‌گوید")
        self.assertEqual(results[0]["section_label"], "ماده 7")

    def test_known_item_questions_are_deterministic_and_answerable(self):
        first = make_known_item_questions(self.org, count=10, db_path=self.db)
        second = make_known_item_questions(self.org, count=10, db_path=self.db)
        self.assertEqual(first, second)
        self.assertTrue(first)
        for item in first:
            self.assertGreaterEqual(len(item["question"].split()), 2)
            self.assertIn("title_contains", item["expect"])
        metrics = evaluate_questions(first, build_retrievers(self.org, k=5, db_path=self.db)["stem"], 5)
        self.assertGreaterEqual(metrics["hit@5"], 0.9)

    def test_known_item_questions_for_empty_organization(self):
        other = create_organization("خالی", db_path=self.db)
        self.assertEqual(make_known_item_questions(other, db_path=self.db), [])


class PreprocessTests(unittest.TestCase):

    def test_grayscale_and_contrast_stretch(self):
        dull = Image.new("RGB", (40, 40), (120, 120, 120))
        for x in range(20):
            for y in range(40):
                dull.putpixel((x, y), (140, 140, 140))
        out = extractors.preprocess_for_ocr(dull)
        self.assertEqual(out.mode, "L")
        low, high = out.getextrema()
        self.assertLess(low, 20)       # was 120
        self.assertGreater(high, 235)  # was 140

    def test_preprocessing_is_applied_before_tesseract_only_when_enabled(self):
        seen = {}

        class FakeTesseract:
            @staticmethod
            def image_to_string(image, lang=None, config=None):
                seen["mode"] = image.mode
                return "متن"

        image = Image.new("RGB", (10, 10), (200, 10, 10))
        with patch.dict("sys.modules", {"pytesseract": FakeTesseract}):
            with patch.object(extractors, "OCR_PREPROCESS", True):
                extractors._ocr_pil_image(image, [], lang="fas")
                self.assertEqual(seen["mode"], "L")
            with patch.object(extractors, "OCR_PREPROCESS", False):
                extractors._ocr_pil_image(image, [], lang="fas")
                self.assertEqual(seen["mode"], "RGB")


class _FakeDocument(list):
    def close(self):
        pass


class _FakePage:
    def __init__(self, number, log):
        self.number, self.log = number, log

    def render(self, scale=2):
        self.log.append(("render", self.number, threading.current_thread().name))
        return self

    def to_pil(self):
        return f"image-{self.number}"


class ParallelOcrTests(unittest.TestCase):

    def _ocr(self, pages=12):
        warnings: list[str] = []
        ocr = extractors._PdfOcr(Path("x.pdf"), warnings)
        ocr.render_log = []
        ocr._document = _FakeDocument(_FakePage(i, ocr.render_log) for i in range(pages))
        ocr._lang = "fas"
        return ocr, warnings

    def test_results_come_back_in_page_order_and_use_several_threads(self):
        ocr, _ = self._ocr()
        threads, active, peak = set(), [0], [0]
        lock = threading.Lock()

        def fake_ocr(image, warnings, lang=None):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
                threads.add(threading.current_thread().name)
            time.sleep(0.03)
            with lock:
                active[0] -= 1
            return f"text-{image}"

        pages = list(range(12))
        with patch.object(extractors, "_ocr_pil_image", fake_ocr), patch.object(extractors, "OCR_MAX_PAGES", 300):
            ocr.enable_parallel(pages, 3)
            results = [ocr.run(i) for i in pages]
            ocr.close()
        self.assertEqual(results, [f"text-image-{i}" for i in pages])
        self.assertGreater(len(threads), 1)
        self.assertLessEqual(peak[0], 3)
        # PDFium is not thread-safe: every page was rendered by the calling thread
        self.assertEqual({name for kind, _, name in ocr.render_log}, {threading.current_thread().name})

    def test_only_a_small_window_of_rendered_pages_is_kept_in_memory(self):
        ocr, _ = self._ocr(40)
        gate = threading.Event()

        def blocking_ocr(image, warnings, lang=None):
            gate.wait(2)
            return "t"

        with patch.object(extractors, "_ocr_pil_image", blocking_ocr), patch.object(extractors, "OCR_MAX_PAGES", 300):
            ocr.enable_parallel(list(range(40)), 2)
            ocr._submit_window()
            self.assertLessEqual(len(ocr._futures), 4)       # 2 workers * 2
            self.assertLessEqual(len(ocr.render_log), 4)
            gate.set()
            ocr.close()

    def test_page_limit_is_respected(self):
        ocr, _ = self._ocr(10)
        with patch.object(extractors, "_ocr_pil_image", lambda image, warnings, lang=None: "t"), \
             patch.object(extractors, "OCR_MAX_PAGES", 4):
            ocr.enable_parallel(list(range(10)), 2)
            results = [ocr.run(i) for i in range(10)]
            ocr.close()
        self.assertEqual(results[:4], ["t"] * 4)
        self.assertEqual(results[4:], [""] * 6)
        self.assertTrue(ocr.limit_hit)

    def test_single_worker_keeps_the_sequential_path(self):
        ocr, _ = self._ocr(3)
        ocr.enable_parallel([0, 1, 2], 1)
        self.assertEqual(ocr._queue, [])
        with patch.object(extractors, "_ocr_pil_image", lambda image, warnings, lang=None: f"s-{image}"), \
             patch.object(extractors, "OCR_MAX_PAGES", 300):
            self.assertEqual(ocr.run(1), "s-image-1")

    def test_extract_pdf_ocrs_only_bad_pages_when_parallel(self):
        good = "ماده 1 - این صفحه متن سالم و کافی دارد و نیازی به OCR ندارد. " * 4
        pages = [good, "", good, "\x00\x01\x02" * 40, ""]
        called = []

        def fake_run(self, zero_based_page):
            called.append(zero_based_page)
            return "متن خوانده‌شده با OCR که طول کافی دارد و سالم است. " * 3

        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "a.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with patch.object(extractors, "_read_pdf_pages", return_value=pages), \
                 patch.object(extractors._PdfOcr, "run", fake_run), \
                 patch.object(extractors, "OCR_WORKERS", 3):
                units = extractors._extract_pdf(pdf, [])
        self.assertEqual(called, [1, 3, 4])
        self.assertEqual([u["extraction_method"] for u in units], ["pdf_text", "ocr", "pdf_text", "ocr", "ocr"])


if __name__ == "__main__":
    unittest.main()
