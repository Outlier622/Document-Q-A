import unittest
from app.processing.fixed_chunking import FixedSplitter
from evaluation.fixed_baseline import window_document
from evaluation.records import Document, Passage


class FixedTests(unittest.TestCase):
    def test_invalid(self):
        for args in [(0, 0), (5, 5), (3, -1), (2, 3), (True, 0), (4, 1.2)]:
            with self.assertRaises((TypeError, ValueError)):
                FixedSplitter(*args)

    def test_boundaries(self):
        for n in range(32):
            for overlap in (0, 2, 4):
                text = ("甲🙂 ab" * 8)[:n]
                chunks = list(FixedSplitter(5, overlap).split(text))
                self.assertEqual(len(chunks), 0 if not n else 1 + max(0, n-5 + 4-overlap)//(5-overlap))
                for i, c in enumerate(chunks):
                    start = i * (5-overlap)
                    self.assertEqual(c.metadata["start_index"], start)
                    self.assertEqual(c.page_content, text[start:start+5])
                self.assertEqual(text, "".join(c.page_content[overlap if i else 0:]
                                               for i, c in enumerate(chunks)))

    def test_passages(self):
        doc = Document(document_id="doc", title="t", source="fixture", passages=[
            Passage(passage_id=str(i), text=t, kind="paragraph")
            for i, t in enumerate(["ab  cd", "efgh"])])
        chunks, _, text = window_document(doc, FixedSplitter(6, 2))
        self.assertEqual(text, "ab cd efgh")
        self.assertEqual([c.metadata["passages"] for c in chunks], [["0"], ["0", "1"]])
        self.assertEqual(len({c.metadata["chunk_id"] for c in chunks}), 2)

