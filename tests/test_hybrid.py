import unittest
from langchain_core.documents import Document

from app.services.hybrid_index import HybridIndex, fuse, normalize, rrf


class FakeEncoder:
    def encode(self, texts, **kwargs):
        return [[1, 0] if t in ("car", "vehicle") else [0, 1] for t in texts]


def chunk(key, text, uid="paper"):
    return Document(page_content=text, metadata={"document_id": uid, "chunk_id": key})


class RankFusionTests(unittest.TestCase):
    def test_one_based_sum_and_scale_invariance(self):
        a = [("a", 100), ("b", 10)]
        b = [("c", .7), ("b", .2)]
        expected = [("b", 2/62), ("a", 1/61), ("c", 1/61)]
        self.assertEqual(rrf(a, b, k=10), expected)
        self.assertEqual(rrf(b, [("a", 1), ("b", -1)], k=2), expected[:2])

    def test_single_branch(self):
        self.assertEqual(rrf([], [], k=5), [])
        self.assertEqual(rrf([], [("b", 1), ("a", .9)], k=5, constant=0),
                         [("b", 1), ("a", .5)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            rrf([("x", 1), ("x", .5)], [], k=5)
        for k, constant in [(0, 60), (1, -1), (1, True)]:
            with self.assertRaises(ValueError):
                rrf([], [], k=k, constant=constant)

    def test_search_and_default(self):
        docs = [chunk("1", "bus"), chunk("2", "car")]
        index = HybridIndex(docs, FakeEncoder(), rrf_constant=60)
        self.assertEqual(index.similarity_search_with_score("car", 1), [(docs[1], 2/61)])
        self.assertEqual(index.similarity_search("vehicle", 1), [docs[1]])
        self.assertEqual(HybridIndex(docs, FakeEncoder()).similarity_search_with_score("car", 1),
                         [(docs[1], 1.0)])
        with self.assertRaises(ValueError):
            HybridIndex(docs, FakeEncoder(), rrf_constant=60, dense_weight=.8)


class HybridTests(unittest.TestCase):
    def test_merge(self):
        a = [("a", 20), ("x", 18), ("b", 10)]
        b = [("c", .5), ("x", .25), ("d", -.5)]
        result = fuse(a, b, k=3)
        self.assertEqual([i for i, _ in result], ["x", "a", "c"])
        self.assertAlmostEqual(result[0][1], .775)
        self.assertEqual(len(fuse(a, b, k=20)), 5)

    def test_empty_tied_and_endpoints(self):
        tied = [("b", 4), ("a", 4)]
        self.assertEqual(fuse([], tied, k=2), [("b", 1), ("a", 1)])
        self.assertEqual(fuse([], tied, k=2, dense_weight=0), [])
        self.assertEqual(fuse(tied, [], k=2, dense_weight=1), [])
        self.assertEqual(normalize([("id", -1)]), {"id": 1.0})
        self.assertEqual(fuse([], [], k=2), [])

    def test_invalid(self):
        for hits in [[("a", 2), ("a", 1)], [("a", float("nan"))]]:
            with self.assertRaises(ValueError):
                normalize(hits)
        with self.assertRaises(ValueError):
            fuse([], [], k=0)
        with self.assertRaises(ValueError):
            fuse([], [], k=1, dense_weight=-1)

    def test_isolation(self):
        for docs in [[chunk("x","car"),chunk("y","car","other")],
                     [chunk("x","car"),chunk("x","bus")]]:
            with self.assertRaises(ValueError):
                HybridIndex(docs, FakeEncoder())

    def test_dense_fallback_and_metadata(self):
        docs = [chunk("1", "bus"), chunk("2", "car")]
        index = HybridIndex(docs, FakeEncoder())
        self.assertEqual(index.similarity_search("vehicle", 1), [docs[1]])
        self.assertEqual(index.similarity_search_with_score("car", 1)[0], (docs[1], 1.0))
        with self.assertRaises(ValueError):
            index.similarity_search(" ")

