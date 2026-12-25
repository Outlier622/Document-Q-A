"""Single-document BM25 + dense retrieval with score or rank fusion."""
from math import isfinite

from app.services.bm25 import BM25Index
from app.services.dense_index import DenseIndex


def normalize(hits):
    if not hits:
        return {}
    raw = dict(hits)
    if len(raw) != len(hits) or not all(isfinite(v) for v in raw.values()):
        raise ValueError("Expected distinct IDs and finite scores")
    lo, hi = min(raw.values()), max(raw.values())
    return {key: (v - lo) / (hi - lo) if hi > lo else 1.0 for key, v in raw.items()}


def fuse(sparse, dense, *, k, dense_weight=0.5):
    """Input lists contain (chunk_id, score) in descending retrieval order."""
    if type(k) is not int or k < 1 or not 0 <= dense_weight <= 1:
        raise ValueError("Invalid k or dense weight")
    if dense_weight == 1 or (not sparse and dense_weight > 0):
        return list(normalize(dense).items())[:k]
    if not dense or dense_weight == 0:
        return list(normalize(sparse).items())[:k]
    a, b = normalize(sparse), normalize(dense)
    scores = {key: (1-dense_weight)*a.get(key, 0) + dense_weight*b.get(key, 0)
              for key in a.keys() | b.keys()}
    best = {}
    for hits in (sparse, dense):
        for rank, (key, _) in enumerate(hits):
            best[key] = min(rank, best.get(key, rank))
    return sorted(scores.items(), key=lambda pair: (-pair[1], best[pair[0]], pair[0]))[:k]


def rrf(sparse, dense, *, k, constant=60):
    """Sum reciprocal ranks, counting each chunk at most once per input list."""
    if type(k) is not int or k < 1 or type(constant) is not int or constant < 0:
        raise ValueError("Require positive k and nonnegative integer rank constant")
    scores, best = {}, {}
    for ranking in (sparse, dense):
        seen = set()
        for rank, (key, _) in enumerate(ranking, 1):
            if key in seen:
                raise ValueError("Repeated chunk in one ranking")
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1 / (constant + rank)
            best[key] = min(rank, best.get(key, rank))
    return sorted(scores.items(), key=lambda pair: (-pair[1], best[pair[0]], pair[0]))[:k]


class HybridIndex:
    def __init__(self, chunks, encoder, *, dense_weight=0.5, depth=10, rrf_constant=None):
        if rrf_constant is not None and (type(rrf_constant) is not int or rrf_constant < 0
                                         or dense_weight != 0.5):
            raise ValueError("RRF requires a nonnegative integer constant and equal weights")
        self.rrf_constant = rrf_constant
        if type(depth) is not int or depth < 1 or not 0 <= dense_weight <= 1:
            raise ValueError("Invalid candidate depth or dense weight")
        chunks = tuple(chunks)
        self.by_id = {c.metadata.get("chunk_id"): c for c in chunks}
        if len(self.by_id) != len(chunks) or not all(self.by_id):
            raise ValueError("Expected unique nonempty chunk IDs")
        self.sparse = BM25Index(chunks)
        self.dense = DenseIndex(chunks, encoder)
        self.document_id = self.sparse.document_id
        self.depth = depth
        self.dense_weight = dense_weight

    def similarity_search_with_score(self, query, k=5):
        if type(k) is not int or k < 1 or not query.strip():
            raise ValueError("Expected a nonempty query and positive integer k")

        def search(index):
            hits = index.similarity_search_with_score(query, max(k, self.depth))
            return [(doc.metadata["chunk_id"], score) for doc, score in hits]

        sparse, dense = search(self.sparse), search(self.dense)
        if self.rrf_constant is None:
            hits = fuse(sparse, dense, k=k, dense_weight=self.dense_weight)
        else:
            hits = rrf(sparse, dense, k=k, constant=self.rrf_constant)
        return [(self.by_id[key], score) for key, score in hits]

    def similarity_search(self, query, k=5):
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]
