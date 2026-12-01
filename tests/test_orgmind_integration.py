
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import orgmind.answerer as answerer

from orgmind.database import (
    create_organization,
    search_chunks,
)
from orgmind.ingest import ingest_file


# Persian test data is represented with Unicode escapes
# to avoid encoding problems in Windows PowerShell 5.1.

DOCUMENT_TEXT = (
    "\u0647\u0631 \u06a9\u0627\u0631\u0645\u0646\u062f "
    "\u062f\u0631 \u0647\u0631 \u0633\u0627\u0644 "
    "\u06f2\u06f4 \u0631\u0648\u0632 "
    "\u0645\u0631\u062e\u0635\u06cc "
    "\u0627\u0633\u062a\u062d\u0642\u0627\u0642\u06cc "
    "\u062f\u0627\u0631\u062f."
)

QUESTION = (
    "\u0647\u0631 \u06a9\u0627\u0631\u0645\u0646\u062f "
    "\u062f\u0631 \u0647\u0631 \u0633\u0627\u0644 "
    "\u0686\u0646\u062f \u0631\u0648\u0632 "
    "\u0645\u0631\u062e\u0635\u06cc "
    "\u0627\u0633\u062a\u062d\u0642\u0627\u0642\u06cc "
    "\u062f\u0627\u0631\u062f\u061f"
)

EXPECTED_ANSWER = (
    "\u0647\u0631 \u06a9\u0627\u0631\u0645\u0646\u062f "
    "\u062f\u0631 \u0647\u0631 \u0633\u0627\u0644 "
    "\u06f2\u06f4 \u0631\u0648\u0632 "
    "\u0645\u0631\u062e\u0635\u06cc "
    "\u0627\u0633\u062a\u062d\u0642\u0627\u0642\u06cc "
    "\u062f\u0627\u0631\u062f."
)


class OrgMindIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = TemporaryDirectory(
            prefix="orgmind_tests_"
        )

        self.root = Path(self.temp_dir.name)

        self.db_path = self.root / "test_orgmind.db"

        self.storage_dir = self.root / "storage"

        self.document_path = self.root / "policy.txt"

        self.document_path.write_text(
            DOCUMENT_TEXT,
            encoding="utf-8"
        )

        self.org_a = create_organization(
            "Test Organization A",
            self.db_path
        )

        self.org_b = create_organization(
            "Test Organization B",
            self.db_path
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def ingest_document(self):
        return ingest_file(
            self.org_a,
            self.document_path,
            title="Annual Leave Policy",
            db_path=self.db_path,
            storage_dir=self.storage_dir,
        )

    def scoped_search(
        self,
        organization_id,
        question,
        limit=5
    ):
        return search_chunks(
            organization_id,
            question,
            limit=limit,
            db_path=self.db_path,
        )

    def test_ingest_and_retrieve_persian_document(self):

        result = self.ingest_document()

        self.assertEqual(
            result["status"],
            "indexed"
        )

        self.assertGreater(
            result["chunk_count"],
            0
        )

        found = self.scoped_search(
            self.org_a,
            QUESTION
        )

        self.assertGreater(
            len(found),
            0
        )

        self.assertIn(
            "\u06f2\u06f4",
            found[0]["content"]
        )

        self.assertEqual(
            found[0]["organization_id"],
            self.org_a
        )

    def test_search_is_organization_scoped(self):

        self.ingest_document()

        found_a = self.scoped_search(
            self.org_a,
            QUESTION
        )

        found_b = self.scoped_search(
            self.org_b,
            QUESTION
        )

        self.assertGreater(
            len(found_a),
            0
        )

        self.assertEqual(
            found_b,
            []
        )

    def test_duplicate_document_is_not_ingested_twice(self):

        first = self.ingest_document()

        second = self.ingest_document()

        self.assertEqual(
            first["status"],
            "indexed"
        )

        self.assertEqual(
            second["status"],
            "duplicate"
        )

    def test_answer_returns_evidence_and_source(self):

        self.ingest_document()

        with patch.object(
            answerer,
            "search_chunks",
            side_effect=self.scoped_search
        ):

            with patch(
                "orgmind.llm.generate_text",
                return_value=EXPECTED_ANSWER
            ) as mock_ai:

                result = answerer.answer_question(
                    self.org_a,
                    QUESTION,
                    retrieval_limit=3,
                    max_output_tokens=100,
                )

        self.assertEqual(
            result["status"],
            "answered"
        )

        self.assertEqual(
            len(result["sources"]),
            1
        )

        self.assertEqual(
            result["sources"][0]["title"],
            "Annual Leave Policy"
        )

        self.assertEqual(
            result["sources"][0]["filename"],
            "policy.txt"
        )

        self.assertEqual(
            result["sources"][0]["excerpt"],
            DOCUMENT_TEXT
        )

        self.assertIn(
            "\u06f2\u06f4",
            result["answer"]
        )

        mock_ai.assert_called_once()

        sent_input = mock_ai.call_args.kwargs["input_text"]

        self.assertIn(
            DOCUMENT_TEXT,
            sent_input
        )

        self.assertIn(
            "[S1]",
            sent_input
        )

    def test_answer_abstains_without_evidence(self):

        unrelated_question = "astronomy telescope galaxy"

        with patch.object(
            answerer,
            "search_chunks",
            side_effect=self.scoped_search
        ):

            with patch(
                "orgmind.llm.generate_text"
            ) as mock_ai:

                result = answerer.answer_question(
                    self.org_a,
                    unrelated_question
                )

        self.assertEqual(
            result["status"],
            "no_evidence"
        )

        self.assertEqual(
            result["sources"],
            []
        )

        mock_ai.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
