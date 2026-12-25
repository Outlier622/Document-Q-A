from unittest import TestCase
from unittest.mock import patch

from evaluation.rrf_paired import paired
from evaluation.compare_embeddings import metrics


class EmbeddingComparisonTests(TestCase):
    def test_macro_average(self):
        self.assertEqual(metrics([{"recall": 0}, {"recall": .5}]), {"recall": .25})

    def test_paired_direction(self):
        keys = ["hit@5", "recall@5", "mrr@5", "ndcg@5", "evidence@5"]

        def load(name):
            return {}, {"q": dict(document_id="paper", excluded=None, gold_passages=["p"],
                                  metrics=dict.fromkeys(keys, int(name == "candidate")))}

        with patch("evaluation.rrf_paired.load_run", side_effect=load):
            result = paired("baseline", "candidate")
        self.assertEqual(result["metrics"]["hit@5"], dict(delta=1, lower=1, upper=1))

    def test_refuse_unpaired(self):
        with patch("evaluation.rrf_paired.load_run", side_effect=[({}, {"x": {}}), ({}, {})]):
            with self.assertRaises(ValueError):
                paired("a", "b")

