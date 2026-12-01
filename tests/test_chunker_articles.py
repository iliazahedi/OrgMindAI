import unittest

from orgmind.chunker import chunk_units


class ArticleChunkingTests(unittest.TestCase):

    def _labels(self, units, **kw):
        return [c["section_label"] for c in chunk_units(units, **kw)]

    def test_articles_start_new_chunks_with_labels(self):
        text = (
            "ماده ۱ - تعاریف: دانشجو کسی است که ثبت‌نام کرده باشد.\n"
            "ماده ۲ـ مرخصی: هر دانشجو دو ترم مرخصی دارد.\n"
        )
        chunks = chunk_units([{"page_number": 1, "text": text}])
        self.assertEqual([c["section_label"] for c in chunks], ["ماده 1", "ماده 2"])
        self.assertTrue(chunks[0]["content"].startswith("ماده ۱"))

    def test_article_reference_inside_sentence_is_not_a_heading(self):
        text = (
            "ماده ۱ - مقررات کلی.\n"
            "ماده ۲ این آیین‌نامه در مورد مرخصی توضیح می‌دهد.\n"
        )
        chunks = chunk_units([{"page_number": 1, "text": text}])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["section_label"], "ماده 1")

    def test_note_is_attached_to_its_article(self):
        text = "ماده ۴ - اصل ماده.\nتبصره ۱ - استثنا.\n"
        labels = self._labels([{"page_number": 1, "text": text}])
        self.assertEqual(labels, ["ماده 4", "ماده 4، تبصره 1"])

    def test_label_carries_over_page_break_and_is_prefixed(self):
        units = [
            {"page_number": 1, "text": "ماده ۸ - متن ماده که ادامه دارد"},
            {"page_number": 2, "text": "ادامهٔ همان ماده در صفحه بعد."},
        ]
        chunks = chunk_units(units)
        self.assertEqual(chunks[1]["page_number"], 2)
        self.assertEqual(chunks[1]["section_label"], "ماده 8")
        self.assertTrue(chunks[1]["content"].startswith("[ماده 8]"))

    def test_spelled_out_numbers_become_digits(self):
        labels = self._labels([{"page_number": 1, "text": "ماده سه:\nمتن"}])
        self.assertEqual(labels, ["ماده 3"])

    def test_unit_label_is_combined_with_article_label(self):
        units = [{"page_number": None, "section_label": "فصل دوم", "text": "ماده ۱۰ - متن."}]
        self.assertEqual(self._labels(units), ["فصل دوم › ماده 10"])

    def test_documents_without_articles_are_unchanged(self):
        units = [{"page_number": 7, "text": "این یک متن ساده است. " * 80}]
        chunks = chunk_units(units)
        self.assertTrue(len(chunks) > 1)
        self.assertTrue(all(c["page_number"] == 7 and c["section_label"] is None for c in chunks))

    def test_long_article_is_split_and_every_piece_keeps_label(self):
        body = "ماده ۱۵ - " + ("متن طولانی مربوط به این ماده. " * 120)
        chunks = chunk_units([{"page_number": 1, "text": body}])
        self.assertTrue(len(chunks) > 1)
        self.assertTrue(all(c["section_label"] == "ماده 15" for c in chunks))
        self.assertTrue(all("ماده 15" in c["content"] or "ماده ۱۵" in c["content"] for c in chunks))


if __name__ == "__main__":
    unittest.main()
