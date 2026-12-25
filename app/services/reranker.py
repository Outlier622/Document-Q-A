"""Local cross-encoder scoring for document/score retrieval results."""
from math import isfinite


class LocalCrossEncoder:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval().cpu()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected one relevance logit per pair")
        self.limit = min(self.tokenizer.model_max_length, self.model.config.max_position_embeddings)

    def __call__(self, query, passages):
        import torch

        inputs = self.tokenizer([query] * len(passages), passages, padding=True,
                                truncation=True, max_length=self.limit, return_tensors="pt")
        with torch.inference_mode():
            return self.model(**inputs).logits[:, 0].tolist()


def rerank(query, candidates, scorer, k):
    """Return raw logits in descending order, preserving retrieval order on ties."""
    if type(k) is not int or k < 1 or not query.strip():
        raise ValueError("Expected a nonempty query and positive integer k")
    docs = [doc for doc, _ in candidates]
    if not docs:
        return []
    scores = scorer(query, [doc.page_content for doc in docs])
    hits = list(zip(docs, scores, strict=True))
    if any(not isfinite(value) for _, value in hits):
        raise ValueError("Non-finite relevance score")
    return sorted(hits, key=lambda hit: -hit[1])[:k]


class RerankedIndex:
    def __init__(self, index, scorer, depth=10):
        if type(depth) is not int or depth < 1:
            raise ValueError("Expected positive candidate depth")
        self.index, self.scorer, self.depth = index, scorer, depth

    def similarity_search_with_score(self, query, k=5):
        if type(k) is not int or not 1 <= k <= self.depth or not query.strip():
            raise ValueError("Invalid query or k outside reranking depth")
        hits = self.index.similarity_search_with_score(query, k=self.depth)
        return rerank(query, hits, self.scorer, k)

    def similarity_search(self, query, k=5):
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]
