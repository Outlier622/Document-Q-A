import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz

from app.processing.pdf_extract import cached_text, extract_pages
from app.processing.generate_text_chunks import generate_text_chunks_from_pdf


class PDFExtractionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.pdf = Path(folder.name) / "sample.pdf"
        self.cache = self.pdf.with_suffix(".txt")

    def create(self, text, **kwargs):
        with fitz.open() as doc:
            page = doc.new_page()
            if text:
                page.insert_text((50, 90), text)
            doc.save(self.pdf, **kwargs)

    def test_cache_and_ingestion(self):
        self.create("original answer")
        self.cache.write_text("stale")
        chunks = generate_text_chunks_from_pdf(str(self.pdf), str(self.cache))
        self.assertEqual(chunks[0].page_content, "original answer")
        with patch("app.processing.pdf_extract.extract_pages", side_effect=AssertionError):
            self.assertEqual(cached_text(self.pdf, self.cache), "original answer")
        self.cache.write_text("corrupt")
        self.assertEqual(cached_text(self.pdf, self.cache), "original answer")
        self.create("changed answer")
        self.assertEqual(cached_text(self.pdf, self.cache), "changed answer")

    def test_column_order_and_blank_page(self):
        with fitz.open() as doc:
            page = doc.new_page(width=600, height=800)
            page.insert_text((270, 30), "Across both columns")
            for row in range(2):
                for label, x in [("left", 30), ("right", 340)]:
                    page.insert_text((x, 100 + row * 60), f"{label}{row} has six words in this line")
            doc.new_page()
            doc.save(self.pdf)
        text, blank = extract_pages(self.pdf)
        self.assertEqual(blank, "")
        self.assertLess(text.index("left1"), text.index("right0"))
        self.assertTrue(text.startswith("Across both"))

    def test_fallback(self):
        self.create("fallback text")
        for bad in ("", "\ufffd"):
            with patch("app.processing.pdf_extract.page_text", return_value=bad):
                self.assertEqual(list(extract_pages(self.pdf)), ["fallback text"])

    def test_no_text(self):
        self.create("")
        with self.assertRaisesRegex(ValueError, "OCR"):
            cached_text(self.pdf, self.cache)
        self.assertFalse(self.cache.exists())

    def test_image_only_page(self):
        with fitz.open() as doc:
            page = doc.new_page()
            image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20), False)
            image.clear_with(128)
            page.insert_image(page.rect, pixmap=image)
            doc.save(self.pdf)
        with self.assertLogs("app.processing.pdf_extract", level="WARNING") as log:
            with self.assertRaisesRegex(ValueError, "OCR"):
                cached_text(self.pdf, self.cache)
        self.assertIn("1 contain images", log.output[0])

    def test_password(self):
        self.create("private", encryption=fitz.PDF_ENCRYPT_AES_256,
                    owner_pw="owner", user_pw="reader")
        with self.assertRaisesRegex(ValueError, "unlocked"):
            cached_text(self.pdf, self.cache)
        self.assertFalse(self.cache.exists())

