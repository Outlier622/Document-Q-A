"""Offline single-paper embedding + FAISS benchmark. No network fallback."""
import argparse
import hashlib
import json
from pathlib import Path

import faiss

from app.processing.structure_chunking import local_minilm
from app.services.dense_index import DenseIndex
from evaluation.retrieval_benchmark import evaluate
from evaluation.qasper import ROOT
from evaluation.fetch_bge import PINS, ROOT as MODEL_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["minilm", *PINS], default="minilm")
    key = parser.parse_args().model
    if key == "minilm":
        encoder = local_minilm()
        model = "sentence-transformers/all-MiniLM-L6-v2"
        name = "faiss"
    else:
        from sentence_transformers import SentenceTransformer
        revision, expected = PINS[key]
        path = MODEL_ROOT / revision
        with (path / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("BGE weight mismatch")
        encoder = SentenceTransformer(str(path), device="cpu", local_files_only=True)
        model = f"BAAI/bge-{key}-en-v1.5"
        name = f"faiss-bge-{key}"
    config = dict(model=model,
                  dimension=encoder.get_sentence_embedding_dimension(),
                  token_limit=encoder.max_seq_length, device=str(encoder.device),
                  index="IndexFlatIP", similarity="cosine", faiss=faiss.__version__)
    if key in PINS:
        config.update(revision=revision, query_prefix="")
    config["parameter_bytes"] = sum(p.numel()*p.element_size() for p in encoder.parameters())
    print(config, flush=True)
    count = 0

    def build(chunks):
        nonlocal count
        count += 1
        if count % 25 == 0:
            print("Paper", count, flush=True)
        return DenseIndex(chunks, encoder)

    summary, rows = evaluate(build, name, config)
    baseline = json.loads((Path(__file__).parent / "baselines/bm25-dev-v1.json").read_bytes())
    for key in ("chunk_sha256", "scored", "excluded", "questions", "strategy", "scope"):
        if baseline[key] != summary[key]:
            raise ValueError(f"BM25 baseline mismatch: {key}")
    out = ROOT / "runs" / f"{name}-dev-v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
