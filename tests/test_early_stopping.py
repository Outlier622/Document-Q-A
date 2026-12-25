from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from evaluation.early_stopping import Checkpoint, METRIC
from evaluation.train_reranker import PairDataset, fit


class Binary(torch.nn.Linear):
    def forward(self, x):
        return SimpleNamespace(logits=super().forward(
            torch.nn.functional.dropout(x, p=.3, training=self.training)))


class StoppingTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "last.pt"
        self.config = dict(patience=2, min_delta=.01)
        self.model = Binary(1, 1)
        self.opt = torch.optim.AdamW(self.model.parameters())
        self.rng = torch.Generator().manual_seed(2)

    def save(self, cp, score, number):
        return cp.save(self.model, self.opt, self.rng,
                       [dict(epoch=number, metrics={METRIC: score})])

    def test_patience_delta_reset_and_best_is_not_latest(self):
        cp = Checkpoint(self.path, self.config)
        for n, score in enumerate([.4, .405, .5, .5], 1):
            self.assertFalse(self.save(cp, score, n))
        saved = self.model.weight.detach().clone()
        with torch.no_grad():
            self.model.weight.add_(1)
        self.assertTrue(self.save(cp, .3, 5))
        self.assertEqual(cp.best_epoch, 3)
        self.assertTrue(torch.equal(cp.best["weight"], saved))
        restored = Checkpoint(self.path, self.config, resume=True)
        restored.restore(self.model, self.opt, self.rng)
        self.assertTrue(restored.stopped)
        self.assertEqual(restored.bad, 2)
        self.assertTrue(torch.equal(restored.best["weight"], saved))

    def test_failed_write_preserves_previous_checkpoint(self):
        cp = Checkpoint(self.path, self.config)
        self.save(cp, .4, 1)
        before = self.path.read_bytes()
        with patch("torch.save", side_effect=OSError("full")), self.assertRaises(OSError):
            self.save(cp, .5, 2)
        self.assertEqual(self.path.read_bytes(), before)

    def test_guard_incompatible_configuration(self):
        self.save(Checkpoint(self.path, self.config), .5, 1)
        with self.assertRaises(FileExistsError):
            Checkpoint(self.path, self.config).restore(self.model, self.opt, self.rng)
        with self.assertRaises(ValueError):
            Checkpoint(self.path, dict(self.config, seed=3), resume=True).restore(
                self.model, self.opt, self.rng)

    def test_invalid_values(self):
        for settings in (dict(patience=0, min_delta=0), dict(patience=1, min_delta=-1)):
            with self.assertRaises(ValueError):
                Checkpoint(self.path, settings)
        with self.assertRaises(ValueError):
            self.save(Checkpoint(self.path, self.config), float("nan"), 1)

    def test_resume_matches_uninterrupted_dropout_and_shuffle(self):
        data = PairDataset([dict(query="query", passage=str(i), label=i % 2) for i in range(9)])

        def tokenize(queries, texts, **kwargs):
            return {"x": torch.tensor([[float(t)] for t in texts])}

        def train(cp, seed):
            torch.manual_seed(seed)
            model = Binary(1, 1)
            with patch("evaluation.train_reranker.ranking_metrics", return_value={METRIC: .5}):
                rows = fit(model, tokenize, data, data, [], device="cpu", epochs=5,
                           batch_size=3, lr=.01, seed=7, checkpoint=cp)
            return model, [r["train_loss"] for r in rows]

        ref, losses = train(Checkpoint(self.path.with_name("ref.pt"), self.config), 10)
        _, first = train(Checkpoint(self.path, self.config, pause_after=2), 10)
        final, resumed = train(Checkpoint(self.path, self.config, resume=True), 123)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(resumed), 3)
        self.assertEqual(losses, resumed)
        for a, b in zip(ref.parameters(), final.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
