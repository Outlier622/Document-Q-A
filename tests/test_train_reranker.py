from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from evaluation.train_reranker import (
    PairDataset, collator, epoch, ranking_metrics, fit, gradient_probe, load_pretrained)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.modes = []

    def forward(self, x):
        self.modes.append((self.training, torch.is_grad_enabled()))
        return SimpleNamespace(logits=self.linear(x))


class TrainingTests(TestCase):
    def test_probe_preserves_weights_and_clears_gradients(self):
        model = Toy()
        before = [p.detach().clone() for p in model.parameters()]
        batch = ({"x": torch.tensor([[1.], [-1.]])}, torch.tensor([1., 0.]))
        result = gradient_probe(model, batch, "cpu")
        self.assertGreater(result["gradient_norm"], 0)
        self.assertFalse(model.training)
        for p, original in zip(model.parameters(), before, strict=True):
            self.assertTrue(torch.equal(p, original))
            self.assertIsNone(p.grad)

    def test_probe_rejects_disconnected_weights(self):
        model = Toy()
        model.extra = torch.nn.Linear(1, 1)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            gradient_probe(model, ({"x": torch.ones(1, 1)}, torch.ones(1)), "cpu")
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_pretrained_checksum_required(self):
        with patch("evaluation.train_reranker.PATH") as path:
            path.__truediv__.return_value.read_bytes.return_value = b"bad"
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_pretrained()

    def test_update_and_no_grad_validation(self):
        model = Toy()
        loader = [({"x": torch.tensor([[1.], [-1.]])}, torch.tensor([1., 0.]))]
        initial = model.linear.weight.detach().clone()
        epoch(model, loader, "cpu", torch.optim.AdamW(model.parameters(), lr=.01))
        trained = model.linear.weight.detach().clone()
        self.assertFalse(torch.equal(initial, trained))
        _, logits = epoch(model, loader, "cpu")
        self.assertEqual(len(logits), 2)
        self.assertTrue(torch.equal(trained, model.linear.weight))
        self.assertEqual(model.modes, [(True, True), (False, False)])

    def test_pair_inputs_exclude_metadata(self):
        row = dict(query="q", passage="p", label=1, ranks={"rrf": 1})
        dataset = PairDataset([row])

        def tokenize(q, p, **kwargs):
            self.assertEqual((q, p), (["q"], ["p"]))
            self.assertEqual(kwargs["max_length"], 512)
            return {}

        _, labels = collator(tokenize)([dataset[0]])
        self.assertEqual(labels.dtype, torch.float32)
        self.assertEqual(labels.tolist(), [1.])

    def test_grouping_ties_and_missing_gold(self):
        mapping = {"a": {"p"}, "b": {"x"}, "c": {"z"}}
        cases = [(["b", "a"], {"p"}, mapping), (["a", "b"], {"z"}, mapping)]
        scores = ranking_metrics([1, 1, 2, 3], cases)
        self.assertEqual(scores["mrr@5"], .25)
        self.assertEqual(scores["hit@5"], .5)
        for bad in ([1], [1, 2, 3, 4, 5]):
            with self.assertRaises(ValueError):
                ranking_metrics(bad, cases)

    def test_nonfinite_loss(self):
        with self.assertRaises(ValueError):
            epoch(Toy(), [({"x": torch.tensor([[float("nan")]])}, torch.tensor([1.]))], "cpu")

    def test_invalid_training_settings(self):
        with self.assertRaises(ValueError):
            fit(None, None, None, None, None, device="cpu", epochs=0,
                batch_size=8, lr=.001, seed=30)
