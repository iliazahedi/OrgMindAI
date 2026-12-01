import unittest

from orgmind.chunker import _HEADING_RE, _heading_label, _words_to_number, chunk_units


def label_of(line):
    match = _HEADING_RE.search(line)
    return _heading_label(match, None)[0] if match else None


class CompoundNumberTests(unittest.TestCase):

    def test_words_to_number(self):
        self.assertEqual(_words_to_number("بیست و یک"), "21")
        self.assertEqual(_words_to_number("نود و نه"), "99")
        self.assertEqual(_words_to_number("سیزده"), "13")
        self.assertEqual(_words_to_number("سی"), "30")
        self.assertEqual(_words_to_number("۱۲"), "12")
        self.assertEqual(_words_to_number("واحده"), "واحده")

    def test_compound_word_article_is_a_heading(self):
        self.assertEqual(label_of("ماده بیست و یک - حقوق کارکنان"), "ماده 21")
        self.assertEqual(label_of("ماده سی و پنج: جریمه"), "ماده 35")

    def test_prefix_words_do_not_confuse_numbers(self):
        # «سی» must not swallow «سیزده», «پنج» must not swallow «پنجاه»
        self.assertEqual(label_of("ماده سیزده - الف"), "ماده 13")
        self.assertEqual(label_of("ماده پنجاه - ب"), "ماده 50")

    def test_repeated_article_keeps_suffix(self):
        self.assertEqual(label_of("ماده ۵ مکرر - تبصره‌ها"), "ماده 5 مکرر")

    def test_reference_inside_sentence_is_still_not_a_heading(self):
        self.assertIsNone(label_of("ماده بیست و یک این قانون اشاره دارد"))

    def test_chunks_carry_compound_article_label(self):
        text = "ماده بیست و یک - هر کارمند ۲۴ روز مرخصی دارد.\nماده بیست و دو - ساعت کار ۴۴ ساعت است."
        chunks = chunk_units([{"page_number": 1, "text": text}])
        self.assertEqual([c["section_label"] for c in chunks], ["ماده 21", "ماده 22"])


if __name__ == "__main__":
    unittest.main()
