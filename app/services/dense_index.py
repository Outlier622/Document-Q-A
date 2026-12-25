"""Exact cosine retrieval over one document's chunks using FAISS."""
import faiss
import numpy as np


class DenseIndex:
    def __init__(self, chunks, encoder):
        self.chunks = tuple(chunks)
        ids = {chunk.metadata.get("document_id") for chunk in self.chunks}
        if len(ids) != 1 or not all(ids):
            raise ValueError("Expected chunks from a single identified document")
        self.document_id, = ids
        self.encoder = encoder
        vectors = self._encode([c.page_content for c in self.chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts):
        vectors = np.array(self.encoder.encode(texts, show_progress_bar=False),
                           dtype="float32", order="C", copy=True)
        if (vectors.ndim != 2 or len(vectors) != len(texts) or
                not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any()):
            raise ValueError("Expected one finite nonzero vector per text")
        faiss.normalize_L2(vectors)
        return vectors

    def similarity_search_with_score(self, query, k=5):
        if type(k) is not int or k < 1 or not query.strip():
            raise ValueError("Expected a nonempty query and positive integer k")
        vector = self._encode([query])
        if vector.shape[1] != self.index.d:
            raise ValueError("Query dimension mismatch")
        scores, indices = self.index.search(vector, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for i, s in zip(indices[0], scores[0])]

    def similarity_search(self, query, k=5):
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]
