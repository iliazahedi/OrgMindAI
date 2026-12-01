import json
import os
import unittest
from unittest.mock import patch

import orgmind.answerer as answerer
import orgmind.llm as llm


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class LlmConfigTests(unittest.TestCase):

    def test_num_ctx_comes_from_environment(self):
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "6144"}):
            self.assertEqual(llm.get_num_ctx(), 6144)

    def test_invalid_values_fall_back_to_defaults(self):
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "abc", "OLLAMA_TIMEOUT": "-5"}):
            self.assertEqual(llm.get_num_ctx(), 4096)
            self.assertEqual(llm.get_timeout(), 5)  # clamped to the minimum

    def test_request_payload_uses_configured_context(self):
        captured = {}

        def fake_urlopen(request, timeout=None):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResponse({"message": {"content": "پاسخ"}})

        env = {"OLLAMA_NUM_CTX": "3000", "OLLAMA_TIMEOUT": "42", "AI_PROVIDER": "ollama"}
        with patch.dict(os.environ, env), \
             patch("orgmind.llm.urlopen", fake_urlopen):
            answer = llm.generate_text("دستورالعمل", "سلام", max_output_tokens=50)
        self.assertEqual(answer, "پاسخ")
        self.assertEqual(captured["body"]["options"]["num_ctx"], 3000)
        self.assertEqual(captured["timeout"], 42)

    def test_report_exposes_context_window(self):
        self.assertIn("num_ctx", llm.get_configuration_report())


class ContextBudgetTests(unittest.TestCase):

    def _chunks(self, n, size):
        return [
            {
                "document_id": f"d{i}", "title": f"سند {i}", "original_filename": f"{i}.txt",
                "page_number": i, "section_label": None, "chunk_id": i, "rank": -1.0,
                "content": ("کلمه " * (size // 5))[:size],
            }
            for i in range(1, n + 1)
        ]

    def _ask(self, chunks, **kwargs):
        seen = {}

        def fake_generate(instructions, input_text, max_output_tokens=900):
            seen["prompt"] = input_text
            return "پاسخ [S1]"

        with patch.object(answerer, "search_chunks", return_value=chunks), \
             patch("orgmind.llm.generate_text", fake_generate):
            result = answerer.answer_question("org", "کلمه چیست؟", **kwargs)
        return result, seen.get("prompt", "")

    def test_sources_stop_when_budget_is_spent(self):
        result, prompt = self._ask(self._chunks(5, 1000), max_context_chars=2500)
        self.assertEqual(len(result["sources"]), 2)
        self.assertIn("[S2]", prompt)
        self.assertNotIn("[S3]", prompt)

    def test_at_least_one_source_is_always_used(self):
        result, _ = self._ask(self._chunks(3, 1000), max_context_chars=100)
        self.assertEqual(len(result["sources"]), 1)

    def test_default_budget_fits_typical_retrieval(self):
        result, _ = self._ask(self._chunks(3, 900))
        self.assertEqual(len(result["sources"]), 3)


if __name__ == "__main__":
    unittest.main()
