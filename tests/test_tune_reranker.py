from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import torch

from evaluation.train_reranker import fit, PairDataset
from evaluation.tune_reranker import best, check_reference


class TuningTests(TestCase):
    def test_selection_order(self):
        def row(ndcg, mrr, hit):
            return {"metrics": {"ndcg@5": ndcg, "mrr@5": mrr, "hit@5": hit, "recall@5": .5}}
        rows = [row(.4, .5, .75), row(.41, .45, .74), row(.41, .46, .70)]
        self.assertIs(best(rows), rows[2])
        self.assertIs(best([rows[0], dict(rows[0])]), rows[0])

    def test_refuse_changed_baseline(self):
        with self.assertRaises(ValueError):
            check_reference(dict(base_sha256="wrong"), "train")

    def test_epoch_hook_and_fixed_validation_batches(self):
        class Binary(torch.nn.Linear):
            def forward(self, x):
                return SimpleNamespace(logits=super().forward(x))

        def tokenizer(queries, passages, **kwargs):
            sizes.append(len(queries))
            return {"x": torch.ones(len(queries), 1)}

        sizes, reports = [], []
        rows = PairDataset([dict(query="q", passage="p", label=i % 2) for i in range(4)])
        with patch("evaluation.train_reranker.ranking_metrics", return_value={"hit@5": .5}):
            history = fit(Binary(1, 1), tokenizer, rows, rows, [], device="cpu",
                          epochs=2, batch_size=2, lr=.001, seed=32,
                          eval_batch_size=4, on_epoch=reports.append)
        self.assertEqual(sizes, [2, 2, 4] * 2)
        self.assertEqual(reports, history)
        self.assertEqual([r["epoch"] for r in reports], [1, 2])
