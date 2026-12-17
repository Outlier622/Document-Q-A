import unittest

from evaluation.normalize_qasper import normalize_paper
from evaluation.records import Question, Reference


class RecordTests(unittest.TestCase):
    def test_links_and_multiple_references(self):
        answer = dict(unanswerable=False, yes_no=False, extractive_spans=[],
                      free_form_answer="", highlighted_evidence=[],
                      evidence=["A  B", "repeat", "FLOAT SELECTED: Fig", "missing"])
        paper = dict(title="Title", abstract="", full_text=[
            dict(section_name="Intro", paragraphs=["A B", "repeat", "repeat"])],
            figures_and_tables=[dict(file="1.png", caption="Fig")],
            qas=[dict(question_id="q", question="Secret question", answers=[
                dict(annotation_id="a", answer=answer),
                dict(annotation_id="b", answer=dict(answer, yes_no=None,
                                                   unanswerable=True, evidence=[]))])])
        doc, [q] = normalize_paper("1", paper)
        self.assertNotIn("Secret question", doc.model_dump_json())
        self.assertEqual(q, Question.model_validate_json(q.model_dump_json()))
        first, second = q.references
        self.assertIs(first.value, False)
        self.assertIsNone(second.value)
        self.assertEqual([e.status for e in first.evidence],
                         ["unique", "ambiguous", "unique", "unmatched"])
        self.assertEqual(first.evidence[2].candidate_ids, ["qasper:1:f0"])
        self.assertTrue(all(p.page is None for p in doc.passages))
        first.evidence[0].candidate_ids.append("foreign")
        with self.assertRaises(ValueError):
            q.check_document(doc)

    def test_invalid_answer(self):
        with self.assertRaises(ValueError):
            Reference(annotation_id="a", kind="yes_no", value="False", evidence=[])
