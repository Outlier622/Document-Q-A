"""Replay step 22 candidates and time only the local reranking stage."""
from hashlib import sha256
import json
from time import perf_counter

from app.services.hybrid_index import rrf
from app.services.reranker import LocalCrossEncoder, rerank
from evaluation.compare_embeddings import metrics
from evaluation.compare_retrievers import load_run, validate
from evaluation.fetch_reranker import MODEL, PATH, REVISION, SHA
from evaluation.retrieval_benchmark import (
    ROOT, corpus, dev_questions, gold, mean, percentile, prepare_chunks, score)
from evaluation.rrf_paired import paired

BASE = "rrf-bge-small"
NAME = "rerank-bge-small"


def run():
    if sha256((PATH / "model.safetensors").read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected model checksum")
    model = LocalCrossEncoder(PATH)
    sources = [load_run(n) for n in ("bm25", "faiss-bge-small")]
    groups = dev_questions()
    digest = sha256()
    before, after = [], []
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        docs = {c.metadata["chunk_id"]: c for c in chunks}
        mapping = {key: set(c.metadata["passages"]) for key, c in docs.items()}
        for key, c in docs.items():
            digest.update((key + "\0" + c.page_content + "\0").encode())
        for q in groups[uid]:
            hits = []
            for _, rows in sources:
                row = rows[q.question_id]
                validate(row, q, mapping)
                hits.append(list(zip(row["ranked"], row["scores"], strict=True)))
            targets, reason = gold(q)
            start = perf_counter()
            fused = rrf(*hits, k=10, constant=60)
            candidates = [(docs[key], s) for key, s in fused]
            middle = perf_counter()
            ranked = rerank(q.question, candidates, model, 10)
            end = perf_counter()
            for results, items, elapsed in ((before, candidates, middle-start),
                                            (after, ranked, end-middle)):
                ids = [doc.metadata["chunk_id"] for doc, _ in items]
                results.append(dict(document_id=uid, question_id=q.question_id, ranked=ids,
                    scores=[s for _, s in items], gold_passages=sorted(targets), excluded=reason,
                    metrics={} if reason else score(ids, targets, mapping), latency_ms=elapsed*1000))
            if len(after) == 1 or len(after) % 100 == 0:
                print(len(after), "queries", flush=True)

    reference = json.loads((ROOT.parents[1] / "baselines/embeddings-dev-v1.json").read_bytes())
    if (digest.hexdigest() != reference["chunk_sha256"] or len(after) != reference["questions"]
            or metrics([r["metrics"] for r in before if r["metrics"]])
            != reference["rrf_replay"]["faiss-bge-small"]):
        raise ValueError("Step 22 mismatch")
    report = {}
    for name, rows in ((BASE, before), (NAME, after)):
        times = [r["latency_ms"] for r in rows]
        scored = [r["metrics"] for r in rows if r["metrics"]]
        config = dict(sources=["bm25", "faiss-bge-small"], depth=10, constant=60)
        if name == NAME:
            config.update(model=MODEL, revision=REVISION, token_limit=model.limit, device="cpu")
        summary = dict(engine=name, config=config, split="dev", chunk_sha256=digest.hexdigest(),
                       questions=len(rows), scored=len(scored), metrics=metrics(scored),
                       timed_stage="rerank" if name == NAME else "fusion",
                       mean_ms=mean(times), p50_ms=percentile(times, 50), p95_ms=percentile(times, 95))
        folder = ROOT / "runs" / f"{name}-dev-v1"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        (folder / "rankings.jsonl").write_text(
            "".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
        report[name] = summary
    report["paired"] = paired(BASE, NAME)
    (ROOT / "runs/rerank-dev-v1.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
