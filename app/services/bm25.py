"""In-memory, single-document BM25 over chunks. Higher scores rank first."""
from collections import Counter, defaultdict
from math import isfinite, log1p
import re
from unicodedata import normalize


def tokenize(text):
    return re.findall(r"[^\W_]+", normalize("NFKC", text).casefold())


class BM25Index:
    def __init__(self, chunks, *, k1=1.5, b=0.75):
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Require finite k1 > 0 and 0 <= b <= 1")
        self.chunks = tuple(chunks)
        ids = {c.metadata.get("document_id") for c in self.chunks}
        if len(ids) != 1 or not all(ids):
            raise ValueError("Index requires chunks from exactly one identified document")
        self.document_id, = ids
        lengths = []
        raw = defaultdict(list)
        for i, chunk in enumerate(self.chunks):
            terms = Counter(tokenize(chunk.page_content))
            lengths.append(sum(terms.values()))
            for term, tf in terms.items():
                raw[term].append((i, tf))
        n = len(lengths)
        average = sum(lengths) / n
        self.postings = {}
        for term, entries in raw.items():
            df = len(entries)
            idf = log1p((n - df + .5) / (df + .5))
            self.postings[term] = [
                (i, idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average)))
                for i, tf in entries
            ]

    def similarity_search_with_score(self, query, k=5):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        scores = defaultdict(float)
        for term in dict.fromkeys(tokenize(query)):
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight
        return [(self.chunks[i], scores[i])
                for i in sorted(scores, key=lambda i: (-scores[i], i))[:k]]

    def similarity_search(self, query, k=5):
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]

