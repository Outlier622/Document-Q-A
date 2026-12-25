from unittest import TestCase
from types import SimpleNamespace

from evaluation.mine_hard_negatives import select, rankings
from evaluation.records import Passage


class MiningTests(TestCase):
    def setUp(self):
        self.docs = {str(i): Passage(passage_id=str(i), kind="paragraph", text=text)
                     for i, text in enumerate(["gold", "  GOLD", "random", "ambiguous",
                                               "possible", "Possible ", "long" * 200, "last"])}
        self.items = [(key, 1/(i+1)) for i, key in enumerate(self.docs)]
        self.hits = dict(bm25=self.items, faiss=self.items[4:], rrf=self.items)

    def encode(self, query, text):
        return SimpleNamespace(ids=range(len(text)+len(query)))

    def draw(self, quota=5):
        return select("d", "q", "why", self.docs, self.hits, {"0", "3"}, {"random"},
                      quota, self, 512)

    def test_exclusions_duplicates_length_and_shortfall(self):
        rows = self.draw()
        self.assertEqual([r["passage_id"] for r in rows], ["4", "7"])
        self.assertEqual(rows[0]["ranks"], dict(bm25=5, faiss=1, rrf=5))
        self.assertTrue(all(r["label"] == 0 and r["negative_type"] == "hard" for r in rows))

    def test_quota_and_order(self):
        self.assertEqual(self.draw(1), self.draw()[:1])
        self.assertEqual(self.draw(0), [])

    def test_no_fallback_outside_top_ten(self):
        self.hits["rrf"] = [(str(i), 1) for i in range(4)] * 3 + [("4", 0)]
        self.assertEqual(self.draw(), [])

    def test_rank_fusion(self):
        def index(keys):
            hits = [(SimpleNamespace(metadata={"chunk_id": k}), 1) for k in keys]
            return SimpleNamespace(similarity_search_with_score=lambda query, k: hits[:k])

        result = rankings(index(["x", "both"]), index(["y", "both"]), "query")
        self.assertEqual(result["rrf"][0][0], "both")
        self.assertAlmostEqual(result["rrf"][0][1], 2/62)
