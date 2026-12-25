from unittest import TestCase

from evaluation.extract_train_evidence import extract
from evaluation.records import Document, Evidence, Passage, Question, Reference


class TrainEvidenceTests(TestCase):
    def setUp(self):
        self.doc = Document(document_id="d", source="test", title="paper", passages=[
            Passage(passage_id=k, kind="paragraph", text=k) for k in "ab"])
        self.ref = Reference(annotation_id="r", kind="yes_no", value=False,
                             evidence=[Evidence(text="a", candidate_ids=["a"])])
        self.q = Question(document_id="d", question_id="q", question="Is it?",
                          references=[self.ref])

    def test_union_with_provenance_and_partial_match(self):
        self.q.references.append(Reference(annotation_id="s", kind="abstractive", value="no",
            evidence=[Evidence(text="b", candidate_ids=["b"]), *self.ref.evidence,
                      Evidence(text="?", candidate_ids=["a", "b"])]))
        row, reason = extract(self.doc, self.q)
        self.assertIsNone(reason)
        self.assertEqual([e["text"] for e in row["evidence"]], ["a", "b"])
        self.assertEqual(row["evidence"][0]["annotation_ids"], ["r", "s"])
        self.assertEqual(row["unresolved"][0]["status"], "ambiguous")
        self.assertNotIn("value", row)

    def test_unanswerable_and_disputed(self):
        self.q.references.append(Reference(annotation_id="s", kind="unanswerable",
                                           value=None, evidence=[]))
        self.assertEqual(extract(self.doc, self.q), (None, "disputed"))
        self.q.references.pop(0)
        self.assertEqual(extract(self.doc, self.q), (None, "unanswerable"))

    def test_no_unique_link(self):
        for ids in ([], ["a", "b"]):
            self.ref.evidence[0].candidate_ids = ids
            self.assertEqual(extract(self.doc, self.q), (None, "no_unique_evidence"))

    def test_wrong_paper(self):
        self.q.document_id = "other"
        with self.assertRaises(ValueError):
            extract(self.doc, self.q)
