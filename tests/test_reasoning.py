import unittest

from evaluation.reasoning import make_case
from evaluation.records import Document, Passage


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(document_id="qasper:x", source="fixture", title="x",
                            passages=[Passage(passage_id="qasper:x:" + key,
                                              kind="paragraph", text=text)
                                      for key, text in [("a", "1,000 pairs"), ("b", "40 pairs")]])
        self.spec = ("x", "Difference?", ("a", "1,000 pairs"), ("b", "40 pairs"), "-", 960)

    def test_grounded_result(self):
        ref = make_case(self.doc, self.spec).references[0]
        self.assertEqual(ref.value, "960")
        self.assertEqual(len(ref.evidence), 2)
        with self.assertRaises(ValueError):
            make_case(self.doc, (*self.spec[:-1], 961))

    def test_single_passage_shortcut(self):
        self.doc.passages.append(Passage(passage_id="summary", kind="abstract",
                                         text="1000 versus 40"))
        with self.assertRaises(ValueError):
            make_case(self.doc, self.spec)
