from unittest import TestCase
from unittest.mock import Mock

from langchain_core.documents import Document

from app.services.adaptive_retrieval import adaptive_search, assess, broaden
from app.services.reranker import rerank


def hit(key):
    return Document(page_content=key, metadata={"chunk_id": key}), 1.0


class AdaptiveTests(TestCase):
    def run_search(self, query, first, second, scores, k=2):
        index = Mock()
        index.by_id = {h[0].metadata["chunk_id"]: h[0] for h in first + second}
        index.similarity_search_with_score.side_effect = [first, second]
        scorer = Mock(side_effect=lambda q, texts: [scores[t] for t in texts])
        ranked, trace = adaptive_search(index, scorer, query, k, rerank)
        self.assertEqual(index.similarity_search_with_score.call_count, trace["rounds"])
        return ranked, trace, scorer

    def test_sufficient_no_retry(self):
        _, trace, scorer = self.run_search("2024 revenue", [hit("2024")], [hit("x")], {"2024": 2})
        self.assertEqual(trace["rounds"], 1)
        self.assertEqual(trace["remaining"], [])
        self.assertEqual(scorer.call_count, 1)

    def test_retry_recovers_and_deduplicates(self):
        q = "What was 2024 revenue?"
        ranked, trace, scorer = self.run_search(q, [hit("2023")],
            [hit("2023"), hit("2024"), hit("2024")], {"2023": 1, "2024": 3})
        self.assertEqual(trace["rounds"], 2)
        self.assertEqual(trace["remaining"], [])
        self.assertEqual(trace["reasons"], ["missing_year"])
        self.assertNotEqual(trace["retry_query"], q)
        self.assertEqual([d.page_content for d, _ in ranked], ["2024", "2023"])
        scorer.assert_called_with(q, ["2024"])

    def test_weak_retry_stops_and_keeps_original(self):
        ranked, trace, _ = self.run_search("costs", [hit("a")], [hit("b")], {"a": -1, "b": -2}, 1)
        self.assertEqual(trace["rounds"], 2)
        self.assertEqual(trace["remaining"], ["low_score"])
        self.assertEqual(ranked[0][0].page_content, "a")

    def test_exhausted_index(self):
        _, trace, _ = self.run_search("2025", [hit("a")], [], {"a": 0})
        self.assertEqual(trace["rounds"], 1)
        self.assertEqual(trace["remaining"], ["low_score", "missing_year"])

    def test_years_require_positive_hits(self):
        self.assertEqual(assess("2023 and 2024", [(hit("2023")[0], 1), (hit("2024")[0], -2)]),
                         (["missing_year"], ["2024"]))
        self.assertIn("not", broaden("What was not reported in 2025?", ["2025"]))
