import unittest
from types import SimpleNamespace

import numpy as np

from evaluation.chunk_sweep import grid, measure, visible_prefixes
from evaluation.sweep_embeddings import VectorCache


class TruncatedTokenizer:
    def __call__(self, texts, **kwargs):
        return dict(offset_mapping=[[(0, 0), (0, 3), (0, 0)] for _ in texts],
                    special_tokens_mask=[[1, 0, 1] for _ in texts])


class SweepTests(unittest.TestCase):
    def test_grid(self):
        configs = set(grid())
        self.assertEqual(len(configs), 78)
        self.assertIn(("fixed", 1000, 20, None), configs)
        self.assertIn(("semantic", 1000, 0, .35), configs)

    def test_offsets_and_special_tokens(self):
        self.assertEqual(list(visible_prefixes(["abc ", "abcdef"], TruncatedTokenizer(), 3)),
                         [4, 3])

    def test_weighted_visible(self):
        model = SimpleNamespace(tokenizer=TruncatedTokenizer(), max_seq_length=3)
        doc = ("abc def", [dict(pid="x", start=0, end=3), dict(pid="y", start=4, end=7)])
        stats = measure(("fixed", 7, 0, None), {"demo": doc}, {"x": 2, "y": 1}, model, None)
        self.assertEqual((stats["intact"], stats["visible"], stats["truncated"]), (3, 2, 1))

    def test_cache_order_and_missing(self):
        with self.assertRaises(ValueError):
            VectorCache().encode(["new"])
        calls = []

        def encode(items, **kwargs):
            calls.append(items)
            return np.array([[1, 0], [0, 1]])

        cache = VectorCache(SimpleNamespace(encode=encode))
        cache.encode(["a", "b", "a"])
        self.assertEqual(np.array(cache.encode(["b", "a"])).tolist(), [[0, 1], [1, 0]])
        self.assertEqual(calls, [["a", "b"]])

