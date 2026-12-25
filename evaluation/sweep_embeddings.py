"""Cache dev-only paragraph embeddings once for a local chunking sweep."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from app.processing.structure_chunking import StructureSplitter, local_minilm
from evaluation.fixed_baseline import FixedSplitter, REPORT, window_document
from evaluation.qasper import ROOT
from evaluation.records import Document
from evaluation.split_qasper import MANIFEST

CACHE = ROOT / "sweep-v1.npz"


def corpus():
    expected = json.loads(REPORT.read_bytes())
    lock = json.loads(MANIFEST.read_bytes())["splits"]["dev"]
    digest = sha256()
    data = {}
    for line in (ROOT / "normalized/dev.documents.jsonl").read_bytes().splitlines():
        doc = Document.model_validate_json(line)
        chunks, positions, text = window_document(doc, FixedSplitter())
        for c in chunks:
            digest.update((c.metadata["chunk_id"] + "\0" + c.page_content + "\0").encode())
        spans = []
        for p in doc.passages:
            if p.passage_id in positions:
                a, b = positions[p.passage_id]
                section = p.passage_id.rsplit(":p", 1)[0] if p.kind == "paragraph" else p.passage_id
                spans.append(dict(start=a, end=b, pid=p.passage_id, section=section,
                                  heading=p.kind == "heading"))
        data[doc.document_id] = (text, spans)
    if sorted(data) != lock["document_ids"] or digest.hexdigest() != expected["window_sha256"]:
        raise ValueError("Dev corpus changed")
    return data


class VectorCache:
    def __init__(self, model=None):
        self.model = model
        self.vectors = {}
        self.used = set()

    def encode(self, texts, **kwargs):
        keys = [sha256(t.encode()).hexdigest() for t in texts]
        self.used.update(keys)
        missing = {k: t for k, t in zip(keys, texts) if k not in self.vectors}
        if missing:
            if self.model is None:
                raise ValueError("Rebuild the dev embedding cache")
            values = self.model.encode(list(missing.values()), **kwargs)
            self.vectors.update(zip(missing, values, strict=True))
        return [self.vectors[k] for k in keys]


if __name__ == "__main__":
    data = corpus()
    cache = VectorCache(local_minilm())
    splitter = StructureSplitter(2000, encoder=cache)
    start = perf_counter()
    for i, (text, spans) in enumerate(data.values(), 1):
        list(splitter.split(text, spans))
        if i % 25 == 0:
            print(i, len(cache.vectors), flush=True)
    seconds = perf_counter() - start
    np.savez(CACHE, keys=list(cache.vectors), vectors=list(cache.vectors.values()), seconds=seconds)
    print("Unique paragraphs:", len(cache.vectors), "seconds:", seconds)
