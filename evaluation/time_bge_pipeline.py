"""Time full BGE-small retrieval with and without reranking in one CPU pass."""
from hashlib import sha256
import json
from time import perf_counter

from app.services.hybrid_index import HybridIndex
from app.services.reranker import LocalCrossEncoder, RerankedIndex
from evaluation.fetch_bge import PINS, ROOT as MODELS
from evaluation.fetch_reranker import PATH, SHA
from evaluation.retrieval_benchmark import ROOT, evaluate
from evaluation.rerank_benchmark import BASE, NAME
from evaluation.compare_retrievers import load_run


def run():
    from sentence_transformers import SentenceTransformer

    revision, checksum = PINS["small"]
    for folder, expected in ((MODELS / revision, checksum), (PATH, SHA)):
        if sha256((folder / "model.safetensors").read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected model checksum")
    encoder = SentenceTransformer(str(MODELS / revision), device="cpu", local_files_only=True)
    scorer = LocalCrossEncoder(PATH)
    timings = []
    base, saved = load_run(BASE)
    _, ranked = load_run(NAME)

    class TimedHybrid(HybridIndex):
        def similarity_search_with_score(self, query, k=5):
            start = perf_counter()
            hits = super().similarity_search_with_score(query, k)
            elapsed = (perf_counter()-start)*1000
            timings.append((elapsed, [doc.metadata["chunk_id"] for doc, _ in hits]))
            return hits

    def build(chunks):
        if not build.count % 25:
            print(build.count, "papers complete", flush=True)
        build.count += 1
        return RerankedIndex(TimedHybrid(chunks, encoder, rrf_constant=60), scorer)

    build.count = 0
    summary, rows = evaluate(build, NAME, {})
    if summary["chunk_sha256"] != base["chunk_sha256"]:
        raise ValueError("Corpus mismatch")
    costs = {}
    for row, (ms, ids) in zip(rows, timings, strict=True):
        key = row["question_id"]
        if ids != saved[key]["ranked"] or row["ranked"] != ranked[key]["ranked"]:
            raise ValueError(f"Live ranking differs from replay for {key}")
        costs[key] = {BASE: ms, NAME: row["latency_ms"]}
    output = dict(chunk_sha256=summary["chunk_sha256"], index_total_ms=summary["index_total_ms"],
                  timings=costs)
    (ROOT / "runs/bge-pipeline-dev-v1.json").write_text(json.dumps(output), encoding="utf8")
    print("Verified", len(costs), "queries")


if __name__ == "__main__":
    run()
