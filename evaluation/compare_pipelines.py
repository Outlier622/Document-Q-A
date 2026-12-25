"""Compare measured single-paper retrieval pipelines on the same dev queries."""
from hashlib import sha256
import json
from math import isfinite

from evaluation.compare_embeddings import metrics
from evaluation.compare_retrievers import load_run, validate
from evaluation.rerank_benchmark import BASE, NAME
from evaluation.retrieval_benchmark import (
    ROOT, corpus, dev_questions, mean, percentile, prepare_chunks)
from evaluation.rrf_paired import paired

SMALL = "faiss-bge-small"
ENGINES = ("bm25", "faiss", "hybrid", "rrf", "faiss-bge-base", SMALL, BASE, NAME)
CONTRASTS = (("bm25", "faiss"), ("faiss", "hybrid"), ("hybrid", "rrf"),
             ("rrf", BASE), (SMALL, BASE), (BASE, NAME), ("bm25", NAME))


def check_runs():
    runs = {name: load_run(name) for name in ENGINES}
    groups = dev_questions()
    digest = sha256()
    keys = []
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for c in chunks:
            digest.update((c.metadata["chunk_id"] + "\0" + c.page_content + "\0").encode())
        for q in groups[uid]:
            key = q.question_id
            keys.append(key)
            for _, rows in runs.values():
                validate(rows[key], q, mapping)
            if set(runs[BASE][1][key]["ranked"]) != set(runs[NAME][1][key]["ranked"]):
                raise ValueError("Reranking changed the candidate set")
    if len(keys) != 1005 or len(set(keys)) != len(keys):
        raise ValueError("Unexpected dev questions")
    for name, (summary, rows) in runs.items():
        scored = [rows[k]["metrics"] for k in keys if rows[k]["metrics"]]
        if (summary["split"] != "dev" or summary["chunk_sha256"] != digest.hexdigest()
                or rows.keys() != set(keys) or len(scored) != 853 or summary["scored"] != 853
                or metrics(scored) != summary["metrics"]):
            raise ValueError(f"Invalid dev run: {name}")
    return runs


def cost(times, build_ms):
    if not times or any(not isfinite(t) or t < 0 for t in [*times, build_ms]):
        raise ValueError("Invalid timings")
    return dict(build_s=build_ms/1000, mean_ms=mean(times), p50_ms=percentile(times, 50),
                p95_ms=percentile(times, 95), build_plus_queries_s=(build_ms+sum(times))/1000)


def compare():
    runs = check_runs()
    pipeline = json.loads((ROOT / "runs/bge-pipeline-dev-v1.json").read_bytes())
    times = pipeline["timings"]
    digest = runs[BASE][0]["chunk_sha256"]
    if (pipeline["chunk_sha256"] != digest or times.keys() != runs[BASE][1].keys()
            or any(t[NAME] < t[BASE] for t in times.values())):
        raise ValueError("Invalid live timing data")
    results = {}
    for name, (summary, rows) in runs.items():
        if name in (BASE, NAME):
            timing = cost([t[name] for t in times.values()], pipeline["index_total_ms"])
        else:
            timing = cost([r["latency_ms"] for r in rows.values()], summary["index_total_ms"])
        results[name] = dict(config=summary["config"], metrics=summary["metrics"], cost=timing)
    return dict(split="dev", scope="single-paper", chunk_sha256=digest, questions=len(times),
                scored=853, pipelines=results, paired=[paired(a, b) for a, b in CONTRASTS])


if __name__ == "__main__":
    result = compare()
    (ROOT / "runs/pipelines-dev-v1.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    for name, row in result["pipelines"].items():
        print(name, row["metrics"]["hit@5"], row["cost"])

