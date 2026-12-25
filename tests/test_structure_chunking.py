import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz

from app.processing.generate_text_chunks import generate_text_chunks_from_pdf
from app.processing.structure_chunking import StructureSplitter


class Encoder:
    def encode(self, texts, **kwargs):
        return [[1, 0] if "apple" in t else [0, 1] for t in texts]


class StructureTests(unittest.TestCase):
    def test_semantic_boundary(self):
        text = "apple apple plum"
        spans = [dict(start=a, end=b, section="fruit") for a,b in [(0,5),(6,11),(12,16)]]
        self.assertEqual(len(list(StructureSplitter().split(text, spans))), 1)
        chunks = list(StructureSplitter(encoder=Encoder()).split(text, spans))
        self.assertEqual([c.page_content for c in chunks], ["apple apple", "plum"])
        self.assertEqual(chunks[1].metadata["start_index"], 12)

    def test_long_unbroken_and_sentence(self):
        for text in ["a"*31, "12345. abcdefghijk", "第一句结束。下一句在这里。"]:
            chunks = list(StructureSplitter(size=10).split(text, [
                dict(start=0, end=len(text), section=None)]))
            self.assertEqual("".join(text.split()),
                             "".join("".join(c.page_content.split()) for c in chunks))
            for c in chunks:
                self.assertLessEqual(len(c.page_content), 10)
                self.assertEqual(c.page_content, text[c.metadata["start_index"]:c.metadata["end_index"]])
        self.assertEqual(chunks[0].page_content, "第一句结束。")

    def test_pdf_sections(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.pdf"
            with fitz.open() as pdf:
                page = pdf.new_page()
                for i, line in enumerate(["Introduction", "apple", "Results", "plum"]):
                    page.insert_text((50, 60+40*i), line)
                pdf.save(path)
            for encoder in (None, Encoder()):
                chunks = generate_text_chunks_from_pdf(path, path.with_suffix(".txt"),
                    structure=StructureSplitter(encoder=encoder))
                self.assertEqual([c.metadata["section"] for c in chunks], ["Introduction", "Results"])
                self.assertTrue(all(len(c.metadata["paragraphs"]) == 2 for c in chunks))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            StructureSplitter(size=0)
        with self.assertRaises(ValueError):
            StructureSplitter(threshold=1.1)

