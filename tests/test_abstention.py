import unittest

from evaluation.abstention import eligible, supplement
from evaluation.records import Question, Reference


def case(key, n=2, doc="d"):
    return Question(question_id=key, document_id=doc, question="Why?",
                    references=[Reference(annotation_id=str(i), kind="unanswerable",
                                          value=None, evidence=[]) for i in range(n)])


class AbstentionTests(unittest.TestCase):
    def test_require_consensus(self):
        self.assertFalse(eligible(case("single", 1)))
        q = case("mixed")
        q.references.append(Reference(annotation_id="other", kind="yes_no",
                                      value=False, evidence=[]))
        self.assertFalse(eligible(q))
        self.assertFalse(eligible(q.model_copy(update={"references": [q.references[0]] * 2})))

    def test_disjoint_and_deterministic(self):
        winner = case("a", 3)
        rows = [case("b", 3), case("c"), winner, case("x", doc="used")]
        for items in (rows, reversed(rows)):
            self.assertEqual(supplement(items, {"used"}), [winner])
