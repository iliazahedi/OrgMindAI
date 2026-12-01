import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from orgmind.cleaning import strip_repeated_lines
from orgmind.security import UploadValidationError, validate_upload


def pages(n, extra=""):
    return [
        {"page_number": i, "text": f"www.homework.ir\n- {i} -\nماده {i} - متن اختصاصی صفحه {i}\n{extra}"}
        for i in range(1, n + 1)
    ]


class CleaningTests(unittest.TestCase):

    def test_repeated_watermark_and_page_numbers_are_removed(self):
        cleaned, removed = strip_repeated_lines(pages(8))
        self.assertNotIn("homework", cleaned[2]["text"])
        self.assertNotIn("- 3 -", cleaned[2]["text"])
        self.assertIn("متن اختصاصی صفحه 3", cleaned[2]["text"])
        self.assertTrue(removed)

    def test_legal_headings_are_never_removed(self):
        cleaned, _ = strip_repeated_lines(pages(8))
        self.assertTrue(all(f"ماده {u['page_number']}" in u["text"] for u in cleaned))

    def test_lines_that_only_look_alike_are_kept(self):
        units = [{"page_number": i, "text": f"ردیف {i * 7} مقدار ویژه"} for i in range(1, 9)]
        cleaned, removed = strip_repeated_lines(units)
        self.assertEqual(removed, [])
        self.assertEqual(cleaned, units)

    def test_short_documents_are_untouched(self):
        units = pages(3)
        cleaned, removed = strip_repeated_lines(units)
        self.assertIs(cleaned, units)
        self.assertEqual(removed, [])

    def test_input_is_not_modified(self):
        units = pages(8)
        before = [dict(u) for u in units]
        strip_repeated_lines(units)
        self.assertEqual(units, before)


class UploadValidationTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def test_real_pdf_passes_and_fake_pdf_fails(self):
        validate_upload(self._write("a.pdf", b"%PDF-1.7\n..."))
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("b.pdf", b"MZ\x90\x00 this is an exe"))

    def test_empty_file_is_rejected(self):
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("c.txt", b""))

    def test_docx_must_be_a_real_office_zip(self):
        good = self.dir / "g.docx"
        with zipfile.ZipFile(good, "w") as z:
            z.writestr("word/document.xml", "<w/>")
        validate_upload(good)
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("fake.docx", b"not a zip"))
        other = self.dir / "o.docx"
        with zipfile.ZipFile(other, "w") as z:
            z.writestr("hello.txt", "x")
        with self.assertRaises(UploadValidationError):
            validate_upload(other)

    def test_zip_bomb_is_rejected(self):
        bomb = self.dir / "bomb.xlsx"
        with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("xl/workbook.xml", "<w/>")
            z.writestr("xl/big.xml", b"0" * (30 * 1024 * 1024))
        with self.assertRaises(UploadValidationError):
            validate_upload(bomb)

    def test_images_are_checked_by_signature(self):
        validate_upload(self._write("p.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20))
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("q.png", b"GIF89a" + b"0" * 20))
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("r.webp", b"RIFF0000AVI " + b"0" * 20))

    def test_binary_disguised_as_text_is_rejected_but_utf16_is_fine(self):
        with self.assertRaises(UploadValidationError):
            validate_upload(self._write("t.txt", b"abc\x00\x01\x02def"))
        validate_upload(self._write("u.txt", "سلام".encode("utf-16")))
        validate_upload(self._write("v.txt", "سلام دنیا".encode("utf-8")))


if __name__ == "__main__":
    unittest.main()
