from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import fitz
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.processing.generate_text_chunks import generate_text_chunks_from_pdf
from app.services.document_retrieval_service import retrieve_chunks


class MetadataTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.pdf = Path(folder.name) / "report.pdf"
        self.cache = self.pdf.with_suffix(".txt")
        with fitz.open() as doc:
            doc.set_metadata({"title": "Annual report"})
            page = doc.new_page()
            page.insert_text((60, 80), "Introduction", fontsize=17)
            page.insert_text((60, 140), "First paragraph.")
            page.insert_text((60, 195), "Results", fontsize=17)
            page.insert_text((60, 250), "Second paragraph.")
            doc.new_page()
            doc.new_page().insert_text((60, 90), "Third page body.")
            doc.set_toc([[1, "Appendix", 3]])
            doc.save(self.pdf)

    def test_page_sections_cache(self):
        chunks = generate_text_chunks_from_pdf(self.pdf, self.cache, document_id="id1")
        self.assertEqual([c.metadata["page"] for c in chunks], [1, 3])
        self.assertEqual(chunks[1].metadata["section"], "Appendix")
        self.assertEqual(chunks[0].metadata["title"], "Annual report")
        refs = chunks[0].metadata["paragraphs"]
        self.assertEqual([r["section"] for r in refs], ["Introduction"]*2 + ["Results"]*2)
        self.assertEqual(chunks[0].page_content[refs[1]["start"]:refs[1]["end"]], "First paragraph.")
        with patch("app.processing.pdf_extract.extract_pages", side_effect=AssertionError):
            other = generate_text_chunks_from_pdf(self.pdf, self.cache, document_id="id2")
        self.assertTrue(other[0].metadata["paragraphs"][0]["paragraph_id"].startswith("id2:"))

    def test_upload_name_and_long_paragraph(self):
        with fitz.open() as pdf:
            pdf.new_page().insert_textbox((30, 30, 550, 780), "sample text " * 140)
            pdf.save(self.pdf)
        chunks = generate_text_chunks_from_pdf(self.pdf, self.cache, document_id="upload",
                                               source_name="paper.pdf")
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertEqual(c.metadata["source"], "paper.pdf")
            self.assertEqual(c.metadata["title"], "paper")
            self.assertEqual(c.metadata["paragraphs"][0]["paragraph_id"], "upload:p1:b1")

    def test_faiss_roundtrip(self):
        chunks = generate_text_chunks_from_pdf(self.pdf, self.cache)
        emb = DeterministicFakeEmbedding(size=16)
        index = str(self.pdf.parent / "test_index")
        FAISS.from_documents(chunks, emb).save_local(index)
        store = FAISS.load_local(index, emb, allow_dangerous_deserialization=True)
        hit = retrieve_chunks(store, chunks[1].page_content, 1)[0]
        self.assertEqual(hit["metadata"], chunks[1].metadata)
        self.assertEqual(len(hit["metadata"]["document_id"]), 64)

