from unittest import TestCase

from evaluation.build_positives import positive_pairs


class PositiveTests(TestCase):
    def setUp(self):
        self.row = dict(split="train", document_id="d", question_id="q", query="Why?",
                        evidence=[dict(passage_id="d:p", text="Evidence.", kind="paragraph",
                                       section="Results", annotation_ids=["a", "b"])],
                        unresolved=[dict(candidate_ids=["d:x", "d:y"])])

    def test_only_unique_evidence_and_no_annotation_weighting(self):
        pairs = list(positive_pairs([self.row], {"d"}))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["annotation_ids"], ["a", "b"])
        self.assertEqual(pairs[0]["label"], 1)
        self.assertEqual(pairs[0]["passage"], "Evidence.")

    def test_multiple_passages_for_one_query(self):
        self.row["evidence"].append(dict(self.row["evidence"][0], passage_id="d:s", text="More"))
        pairs = list(positive_pairs([self.row], {"d"}))
        self.assertEqual([p["passage_id"] for p in pairs], ["d:p", "d:s"])

    def test_reject_foreign_or_duplicate_question(self):
        for rows in ([dict(self.row, split="dev")], [dict(self.row, document_id="other")],
                     [self.row, self.row]):
            with self.assertRaises(ValueError):
                list(positive_pairs(rows, {"d"}))

    def test_reject_duplicate_empty_or_foreign_passage(self):
        item = self.row["evidence"][0]
        for evidence in ([item, item], [dict(item, text=" ")], [dict(item, passage_id="x:p")]):
            with self.assertRaises(ValueError):
                list(positive_pairs([dict(self.row, evidence=evidence)], {"d"}))
