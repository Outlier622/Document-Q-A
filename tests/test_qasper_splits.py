import unittest

from evaluation.records import Document, Passage, Question, Reference
from evaluation.split_qasper import Audit


def sample(key, body, qid):
    doc = Document(document_id=key, title=key, source="fixture", passages=[
        Passage(passage_id=key + "-1", kind="paragraph", text=body)])
    q = Question(document_id=key, question_id=qid, question="What is the result?",
                 references=[Reference(annotation_id="a", kind="unanswerable",
                                       value=None, evidence=[])])
    return doc, [q]


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.audit = Audit()
        self.audit.add("train", *sample("a", "Same body!", "q1"))

    def test_cross_split_content(self):
        with self.assertRaisesRegex(ValueError, "Duplicate paragraph"):
            self.audit.add("test", *sample("b", "SAME   body", "q2"))

    def test_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate document_id"):
            self.audit.add("dev", *sample("a", "other", "q2"))
        with self.assertRaisesRegex(ValueError, "Duplicate question_id"):
            self.audit.add("dev", *sample("b", "other", "q1"))

    def test_shared_wording_allowed(self):
        self.audit.add("dev", *sample("b", "", "q2"))
        self.assertEqual(self.audit.no_body, ["b"])
        self.assertEqual(list(self.audit.prompts.values()), [{"train", "dev"}])
