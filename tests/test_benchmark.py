import unittest
from types import SimpleNamespace

from evaluation.benchmark_scores import score, summarize
from evaluation.records import Reference, Evidence


def ref(kind, value, *ids):
    return Reference(annotation_id="a", kind=kind, value=value, evidence=[
        Evidence(text="text", candidate_ids=[pid]) for pid in ids])


def question(*refs):
    return SimpleNamespace(references=refs)


class Scores(unittest.TestCase):
    def test_evidence_must_support_same_reference(self):
        q = question(ref("extractive", ["blue"], "a"), ref("abstractive", "red", "b"))
        result = score(q, "red", {"a"})
        self.assertEqual(result["answer_f1"], 1)
        self.assertEqual(result["grounded_f1"], 0)

    def test_number_and_partial_retrieval(self):
        q = question(ref("abstractive", "425608", "a", "b"))
        result = score(q, "425,608", {"a"})
        self.assertEqual(result["exact_match"], 1)
        self.assertEqual(result["evidence_recall"], .5)
        self.assertEqual(result["grounded_f1"], 0)

    def test_disputed_and_negative(self):
        no = ref("yes_no", False)
        self.assertEqual(score(question(no), "No.", set())["answer_f1"], 1)
        q = question(no, ref("unanswerable", None))
        self.assertIsNone(score(q, "no", set())["answer_f1"])

    def test_failures_and_refusals(self):
        rows = [dict(score(question(r), "Information not found in the document.", set()),
                     latency_ms=10) for r in [ref("unanswerable", None), ref("yes_no", True)]]
        report = summarize(rows + [{"error": "TimeoutError"}])
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["refusal_precision"], .5)
        self.assertEqual(report["refusal_recall"]["mean"], 1)
        self.assertIsNone(report["estimated_usd"])
