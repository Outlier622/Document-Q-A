"""Recompute per-query metrics and compare paired Top-5 hits offline."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite

from evaluation.retrieval_benchmark import corpus, dev_questions, gold, prepare_chunks, score, mean, ROOT


def load_run(name):
    folder = ROOT / "runs" / f"{name}-dev-v1"
    summary = json.loads((folder / "summary.json").read_bytes())
    rows = [json.loads(line) for line in (folder / "rankings.jsonl").read_bytes().splitlines()]
    indexed = {r["question_id"]: r for r in rows}
    if len(indexed) != len(rows) or summary["engine"] != name or summary["questions"] != len(rows):
        raise ValueError(f"Invalid {name} run")
    return summary, indexed


def validate(row, question, mapping):
    targets, reason = gold(question)
    ranks, scores = row["ranked"], row["scores"]
    if (row["document_id"] != question.document_id or row["excluded"] != reason
            or row["gold_passages"] != sorted(targets) or not set(ranks) <= mapping.keys()
            or len(set(ranks)) != len(ranks) or len(ranks) != len(scores) or len(ranks) > 10
            or not all(map(isfinite, scores)) or scores != sorted(scores, reverse=True)):
        raise ValueError(f"Invalid ranking {question.question_id}")
    expected = {} if reason else score(ranks, targets, mapping)
    if row["metrics"] != expected:
        raise ValueError(f"Scoring mismatch {question.question_id}")
    return expected


def compare():
    runs = {name: load_run(name) for name in ("bm25", "faiss")}
    groups = dev_questions()
    digest = sha256()
    rows = []
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for c in chunks:
            digest.update((c.metadata["chunk_id"] + "\0" + c.page_content + "\0").encode())
        for q in groups[uid]:
            pair = {}
            for name, (_, indexed) in runs.items():
                r = indexed[q.question_id]
                if name == "faiss" and len(r["ranked"]) != min(10, len(mapping)):
                    raise ValueError("Incomplete FAISS ranking")
                pair[name] = validate(r, q, mapping)
            if pair["bm25"]:
                rows.append(pair)
    for name, (summary, indexed) in runs.items():
        metrics = {k: mean(row[name][k] for row in rows) for k in rows[0][name]}
        if (summary["chunk_sha256"] != digest.hexdigest() or len(indexed) != 1005
                or len(rows) != summary["scored"] or metrics != summary["metrics"]):
            raise ValueError(f"Inconsistent {name} summary")
    hits = Counter()
    for r in rows:
        b, f = r["bm25"]["hit@5"], r["faiss"]["hit@5"]
        hits[("neither", "bm25_only", "faiss_only", "both")[b + 2*f]] += 1
    return dict(scored=len(rows), hit_at_5=hits,
                delta={k: mean(r["faiss"][k]-r["bm25"][k] for r in rows)
                       for k in rows[0]["bm25"]})


if __name__ == "__main__":
    result = compare()
    (ROOT / "runs/faiss-dev-v1/paired.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
