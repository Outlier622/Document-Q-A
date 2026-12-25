"""Cache BGE-small vectors for train-only paragraph retrieval in batches."""
from hashlib import sha256
import json

import numpy as np

from evaluation.build_positives import BASELINE, DEST as POSITIVES, OUT
from evaluation.fetch_bge import PINS, ROOT
from evaluation.records import Document
from evaluation.split_qasper import MANIFEST

REVISION, CHECKSUM = PINS["small"]
CACHE = OUT / "bge-small-train-v1"
BATCH = 32


def corpus():
    meta = json.loads(BASELINE.with_name("train-positives-v1.json").read_bytes())
    raw = POSITIVES.read_bytes()
    if sha256(raw).hexdigest() != meta["data_sha256"]:
        raise ValueError("Positive data changed")
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    allowed = set(splits["train"]["document_ids"])
    if any(allowed.intersection(splits[s]["document_ids"]) for s in ("dev", "test")):
        raise ValueError("Training split overlaps held-out papers")
    queries = {}
    for p in map(json.loads, raw.splitlines()):
        if p["document_id"] not in allowed or p["split"] != "train":
            raise ValueError("Invalid split")
        if not p["over_limit"]:
            queries.setdefault(p["document_id"], {})[p["question_id"]] = p["query"]
    with (OUT.parent / "normalized/train.documents.jsonl").open(encoding="utf8") as f:
        for line in f:
            doc = Document.model_validate_json(line)
            if doc.document_id in queries:
                passages = [p for p in doc.passages if p.kind == "paragraph" and p.text.strip()]
                yield doc.document_id, passages, queries.pop(doc.document_id)
    if queries:
        raise ValueError("Missing documents")


def text_batches():
    texts = set()
    for _, passages, queries in corpus():
        texts.update(p.text for p in passages)
        texts.update(queries.values())
    ordered = sorted(texts, key=lambda t: (len(t), t))
    for i in range(0, len(ordered), 1024):
        batch = ordered[i:i+1024]
        digest = sha256(json.dumps([REVISION, BATCH, batch]).encode()).hexdigest()
        yield CACHE / (digest + ".npy"), batch


def load_vectors():
    vectors = {}
    for path, batch in text_batches():
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape != (len(batch), 384) or not np.isfinite(matrix).all():
            raise ValueError("Invalid cached vectors")
        vectors.update(zip(batch, matrix, strict=True))
    return vectors


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    folder = ROOT / REVISION
    if sha256((folder / "model.safetensors").read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected model checksum")
    encoder = SentenceTransformer(str(folder), device="cpu", local_files_only=True)
    CACHE.mkdir(exist_ok=True)
    batches = list(text_batches())
    for i, (path, batch) in enumerate(batches, 1):
        if not path.exists():
            matrix = encoder.encode(batch, batch_size=BATCH, show_progress_bar=False)
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, matrix, allow_pickle=False)
            tmp.replace(path)
        print(i, "/", len(batches), "batches complete", flush=True)
