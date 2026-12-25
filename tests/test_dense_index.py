import unittest

import numpy as np
from langchain_core.documents import Document

from app.services.dense_index import DenseIndex
from evaluation.compare_retrievers import validate
from evaluation.records import Question, Reference


class Encoder:
    vectors = {"a": [1, 0], "b": [100, 100], "c": [-1, 0], "q": [9, 0],
               "zero": [0, 0], "bad": [np.nan, 1], "other": [1, 2, 3]}

    def encode(self, texts, **kwargs):
        return [self.vectors[t] for t in texts]


def doc(key, uid="paper"):
    return Document(page_content=key, metadata={"document_id": uid, "chunk_id": key})


class DenseTests(unittest.TestCase):
    def test_cosine_not_raw_inner_product(self):
        index = DenseIndex([doc("b"), doc("a"), doc("c")], Encoder())
        hits = index.similarity_search_with_score("q", 10)
        self.assertEqual([d.metadata["chunk_id"] for d, _ in hits], ["a", "b", "c"])
        np.testing.assert_allclose([s for _, s in hits], [1, 2**-.5, -1], atol=1e-6)
        self.assertEqual(index.similarity_search("q", 1), [doc("a")])

    def test_index_isolation(self):
        for chunks in ([], [doc("a", "")], [doc("a"), doc("b", "other")]):
            with self.assertRaises(ValueError):
                DenseIndex(chunks, Encoder())

    def test_invalid_vectors(self):
        for key in ("bad", "zero"):
            with self.assertRaises(ValueError):
                DenseIndex([doc(key)], Encoder())
        index = DenseIndex([doc("a")], Encoder())
        for query, k in [("zero", 1), ("bad", 1), ("other", 1), ("", 1), ("q", 0)]:
            with self.assertRaises(ValueError):
                index.similarity_search(query, k)

    def test_excluded_queries_still_checked(self):
        q = Question(document_id="paper", question_id="q", question="why",
                     references=[Reference(annotation_id="x", kind="unanswerable",
                                           value=None, evidence=[])])
        r = dict(document_id="paper", excluded="unanswerable", gold_passages=[],
                 ranked=["a"], scores=[1.0], metrics={})
        self.assertEqual(validate(r, q, {"a": set()}), {})
        with self.assertRaises(ValueError):
            validate(r, q, {"b": set()})

