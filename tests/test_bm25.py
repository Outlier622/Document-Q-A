import math
import unittest

from langchain_core.documents import Document

from app.services.bm25 import BM25Index, tokenize
from evaluation.retrieval_benchmark import score


def doc(text, uid="d"):
    return Document(page_content=text, metadata={"document_id": uid})


class SparseTests(unittest.TestCase):
    def test_formula_and_normalization(self):
        idx = BM25Index([doc("alpha alpha"), doc("other")])
        hits = idx.similarity_search_with_score("ALPHA alpha")
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0][1], math.log(2) * 5 / (2 + 1.5*(.25 + .75*2/1.5)))
        self.assertEqual(tokenize("ＢERT-base_2026"), ["bert", "base", "2026"])

    def test_length_and_tie(self):
        docs = [doc("x a b"), doc("x a"), doc("x b")]
        self.assertEqual(BM25Index(docs).similarity_search("x", 2), docs[1:])
        self.assertEqual(BM25Index(docs, b=0).similarity_search("x", 2), docs[:2])

    def test_empty_and_invalid(self):
        self.assertEqual(BM25Index([doc("...")]).similarity_search("x"), [])
        with self.assertRaises(ValueError):
            BM25Index([doc("a"), doc("b", "other")])
        for kwargs in (dict(k1=0), dict(b=2)):
            with self.assertRaises(ValueError):
                BM25Index([doc("x")], **kwargs)
        with self.assertRaises(ValueError):
            BM25Index([doc("x")]).similarity_search("x", 0)

    def test_ranks(self):
        passages = {"a": {"x"}, "b": {"y"}, "c": {"x"}, "d": {"z"}}
        result = score(["d", "a", "b"], {"x", "y"}, passages)
        self.assertEqual(result["hit@1"], 0)
        self.assertEqual(result["recall@3"], 2/3)
        self.assertEqual(result["evidence@3"], 1)
        self.assertEqual(result["mrr@3"], .5)
        self.assertAlmostEqual(result["ndcg@3"], (1/math.log2(3)+.5)/(1+1/math.log2(3)+.5))
        self.assertEqual(score([], {"x"}, passages)["recall@10"], 0)

    def test_duplicate_or_unknown(self):
        for ranks in (["a", "a"], ["b"]):
            with self.assertRaises(ValueError):
                score(ranks, {"x"}, {"a": {"x"}})

