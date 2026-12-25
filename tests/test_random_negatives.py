from types import SimpleNamespace
from unittest import TestCase

from evaluation.build_random_negatives import sample
from evaluation.records import Passage


class RandomNegativeTests(TestCase):
    def setUp(self):
        self.row = dict(question_id="q", query="why?", document_id="d",
                        evidence=[dict(passage_id="d:0")],
                        unresolved=[dict(candidate_ids=["d:1", "d:2"])])
        self.docs = [Passage(passage_id=f"d:{i}", kind="paragraph", text=text)
                     for i, text in enumerate(["gold", "maybe", "maybe", " GOLD ", "Maybe",
                                               "repeated", "ok", " OK ", "other", ""])]
        self.docs.append(Passage(passage_id="d:h", kind="heading", text="Heading"))

    def encode(self, query, text):
        return SimpleNamespace(ids=range(len(query) + len(text)))

    def draw(self, count, limit=512):
        return sample(self.row, self.docs, {"repeated"}, count, self, limit)

    def test_exclusions_and_shortage(self):
        rows = self.draw(10)
        self.assertEqual(sorted(r["passage"].strip().lower() for r in rows), ["ok", "other"])
        self.assertTrue(all(r["negative_type"] == "random" and r["label"] == 0 for r in rows))

    def test_deterministic_without_replacement(self):
        result = self.draw(2)
        self.docs.reverse()
        self.assertEqual(result, self.draw(2))
        self.assertEqual(result[:1], self.draw(1))

    def test_length_limit(self):
        self.assertEqual(self.draw(1, 5), [])
        self.assertEqual(self.draw(2, 6)[0]["pair_tokens"], 6)

    def test_no_quota(self):
        self.assertEqual(self.draw(0), [])
