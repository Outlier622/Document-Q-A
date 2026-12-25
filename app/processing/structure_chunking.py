"""Page/document-local grouping of paragraphs, optionally by semantic similarity."""
from dataclasses import dataclass
import re

import numpy as np
from langchain_core.documents import Document


@dataclass(frozen=True)
class StructureSplitter:
    size: int = 1000
    encoder: object = None
    threshold: float = 0.35

    def __post_init__(self):
        if type(self.size) is not int or self.size < 1 or not -1 <= self.threshold <= 1:
            raise ValueError("Require positive integer size and cosine threshold in [-1, 1]")

    @property
    def strategy(self):
        return "semantic" if self.encoder is not None else "structure"

    def _cuts(self, text, spans):
        if self.encoder is None:
            return set()
        pairs = [i for i in range(1, len(spans))
                 if spans[i]["section"] == spans[i-1]["section"]
                 and spans[i]["end"] - spans[i-1]["start"] <= self.size
                 and not spans[i-1].get("heading")]
        if not pairs:
            return set()
        indices = sorted({j for i in pairs for j in (i-1, i)})
        inputs = [text[spans[j]["start"]:spans[j]["end"]] for j in indices]
        vectors = self.encoder.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
        by_id = dict(zip(indices, vectors, strict=True))
        return {i for i in pairs if np.dot(by_id[i-1], by_id[i]) < self.threshold}

    def _long(self, text, start, end):
        while end - start > self.size:
            limit = start + self.size
            region = text[start + self.size // 2:limit]
            ends = list(re.finditer(r"[.!?](?=\s)|[。！？।]", region))
            stop = limit - len(region) + ends[-1].end() if ends else limit
            if not ends and " " in region:
                stop = limit - len(region) + region.rindex(" ")
            if stop <= start:
                stop = limit
            yield start, stop
            start = stop
            while start < end and text[start].isspace():
                start += 1
        if start < end:
            yield start, end

    def split(self, text, spans):
        cuts = self._cuts(text, spans)
        ranges = []
        for i, span in enumerate(spans):
            a, b = span["start"], span["end"]
            if b - a > self.size:
                ranges.extend(self._long(text, a, b))
            elif (ranges and i not in cuts and span["section"] == spans[i-1]["section"]
                  and b - ranges[-1][0] <= self.size):
                ranges[-1] = (ranges[-1][0], b)
            else:
                ranges.append((a, b))
        for start, end in ranges:
            yield Document(page_content=text[start:end], metadata={
                "start_index": start, "end_index": end, "strategy": self.strategy,
                "chunk_size": self.size, "chunk_overlap": 0,
            })


def local_minilm():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)

