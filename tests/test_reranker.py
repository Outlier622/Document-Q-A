from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from app.services.reranker import RerankedIndex, rerank


class RerankingTests(TestCase):
    def setUp(self):
        self.docs = [SimpleNamespace(page_content=s, metadata={"chunk_id": s}) for s in "abc"]
        self.hits = list(zip(self.docs, [3, 2, 1]))

    def test_rerank_before_cutoff_preserves_metadata_and_ties(self):
        index = Mock()
        index.similarity_search_with_score.return_value = self.hits
        scorer = Mock(return_value=[-3, -3, 2])
        pipeline = RerankedIndex(index, scorer, depth=3)
        self.assertEqual(pipeline.similarity_search("query", 2), [self.docs[2], self.docs[0]])
        index.similarity_search_with_score.assert_called_once_with("query", k=3)
        scorer.assert_called_once_with("query", list("abc"))
        self.assertIs(pipeline.similarity_search_with_score("query", 1)[0][0], self.docs[2])

    def test_empty_candidates_skip_model(self):
        scorer = Mock()
        self.assertEqual(rerank("query", [], scorer, 5), [])
        scorer.assert_not_called()

    def test_invalid_scores(self):
        for values in ([1], [1, 2, 3, 4], [1, 2, float("nan")], [1, 2, float("inf")]):
            with self.assertRaises(ValueError):
                rerank("query", self.hits, Mock(return_value=values), 2)

    def test_invalid_depth_and_query(self):
        with self.assertRaises(ValueError):
            RerankedIndex(None, None, depth=0)
        index = RerankedIndex(None, None)
        for query, k in (("", 1), ("q", 0), ("q", 11), ("q", True)):
            with self.assertRaises(ValueError):
                index.similarity_search(query, k)
