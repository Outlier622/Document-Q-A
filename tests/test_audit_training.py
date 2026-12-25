from unittest import TestCase
from evaluation.audit_training import matches, check, screen


class AuditTrainingTests(TestCase):
    def test_phrases_and_boundaries(self):
        refs = [dict(kind="extractive", value=["10", "ten neural networks"]),
                dict(kind="yes_no", value=True)]
        self.assertEqual(matches("110 cases.", refs), set())
        self.assertEqual(matches("Ten neural-networks", refs), {"long_answer"})
        self.assertEqual(matches("10 CNNs", refs), {"short_answer"})

    def test_ambiguous_candidate_cannot_be_negative(self):
        row = dict(document_id="d", passage_id="p", label=0, negative_type="hard",
                   query="why", passage="text", kind="paragraph", section=None,
                   split="train", pair_tokens=8, over_limit=False)
        q = dict(question="why", document_id="d", question_id="q", references=[
            dict(kind="yes_no", annotation_id="a", evidence=[dict(candidate_ids=["x","p"])])])
        with self.assertRaises(ValueError):
            check(row, "hard", q, dict(text="text", kind="paragraph", section=None))

    def test_review_exclusion_deduplication_and_orphans(self):
        pos = dict(question_id="q", passage_id="a", query="why", passage="yes", label=1)
        neg = dict(pos, passage_id="b", passage="no", label=0)
        duplicate = dict(neg, passage_id="c", passage="No!")
        self.assertEqual(screen([pos, neg, duplicate], []), [pos, neg])
        self.assertEqual(screen([pos, neg], [pos]), [])
        self.assertEqual(screen([pos, neg], [neg]), [])
