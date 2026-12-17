import unittest
from types import SimpleNamespace

from evaluation.sample_qasper import category, multi, select


def case(doc, key):
    return SimpleNamespace(document_id=doc, question_id=key)


class SampleTests(unittest.TestCase):
    def test_proportions_and_order(self):
        groups = {"a": [case(str(i), str(i)) for i in range(4)],
                  "b": [case("0", "x"), case("1", "y")]}
        result = select(groups, 3)
        self.assertEqual(sum(k == "a" for k, _ in result), 2)
        self.assertEqual(len({q.document_id for _, q in result}), 3)
        self.assertEqual(result, select({k: v[::-1] for k, v in groups.items()}, 3))

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            select({"a": [case("d", "1"), case("d", "2")]}, 2)

    def test_disagreement_and_evidence(self):
        a = SimpleNamespace(status="unique", candidate_ids=["a"])
        b = SimpleNamespace(status="unique", candidate_ids=["b"])
        q = SimpleNamespace(references=[
            SimpleNamespace(kind="extractive", evidence=[a, a]),
            SimpleNamespace(kind="unanswerable", evidence=[])])
        self.assertEqual(category(q), "disputed")
        self.assertFalse(multi(q, {"a", "b"}))
        q.references[0].evidence.append(b)
        self.assertTrue(multi(q, {"a", "b"}))
