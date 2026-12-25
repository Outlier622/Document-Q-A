"""Exact Python character windows. Offsets are zero-based and end-exclusive."""
from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class FixedSplitter:
    size: int = 1000
    overlap: int = 200

    def __post_init__(self):
        if type(self.size) is not int or type(self.overlap) is not int:
            raise TypeError("size and overlap must be integers")
        if not 0 <= self.overlap < self.size:
            raise ValueError("Require 0 <= overlap < size")

    def split(self, text):
        for start in range(0, len(text), self.size - self.overlap):
            end = min(start + self.size, len(text))
            yield Document(page_content=text[start:end], metadata={
                "start_index": start, "end_index": end, "strategy": "fixed",
                "chunk_size": self.size, "chunk_overlap": self.overlap,
            })
            if end == len(text):
                break
