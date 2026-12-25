"""Replay paired rankings to check weighted fusion or RRF offline."""
import argparse
from collections import Counter
import json
from math import isclose

from app.services.hybrid_index import fuse, rrf
from evaluation.compare_retrievers import load_run, validate
from evaluation.retrieval_benchmark import corpus, dev_questions, gold, prepare_chunks, score, mean, ROOT


def replay(check_live=True, use_rrf=False):
    sparse, a = load_run("bm25")
    dense, b = load_run("faiss")
    if a.keys() != b.keys() or sparse["chunk_sha256"] != dense["chunk_sha256"]:
        raise ValueError("Incompatible rankings")
    sources = {"bm25": a, "faiss": b}
    if use_rrf:
        weighted, sources["hybrid"] = load_run("hybrid")
        if weighted["chunk_sha256"] != dense["chunk_sha256"] or sources["hybrid"].keys() != a.keys():
            raise ValueError("Different weighted corpus")
    if check_live:
        summary, live = load_run("rrf" if use_rrf else "hybrid")
        if live.keys() != a.keys() or summary["chunk_sha256"] != dense["chunk_sha256"]:
            raise ValueError("Different hybrid corpus")
    questions = dev_questions()
    results = []
    wins = Counter()
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for q in questions[uid]:
            key = q.question_id
            inputs = []
            for r in (a[key], b[key]):
                validate(r, q, mapping)
                inputs.append(list(zip(r["ranked"], r["scores"], strict=True)))
            if use_rrf:
                validate(sources["hybrid"][key], q, mapping)
            fused = rrf(*inputs, k=10, constant=60) if use_rrf else fuse(*inputs, k=10)
            ranked = [pid for pid, _ in fused]
            if check_live:
                row = live[key]
                validate(row, q, mapping)
                if ranked != row["ranked"] or any(not isclose(x, y, abs_tol=1e-6)
                        for (_, x), y in zip(fused, row["scores"], strict=True)):
                    raise ValueError(f"Ranking mismatch: {key}")
            targets, reason = gold(q)
            if reason:
                continue
            metrics = score(ranked, targets, mapping)
            results.append(metrics)
            for name, source in sources.items():
                change = metrics["hit@5"] - source[key]["metrics"]["hit@5"]
                wins[name + ("_gained" if change > 0 else "_lost" if change < 0 else "_tied")] += 1
    stats = {k: mean(r[k] for r in results) for k in results[0]}
    if len(results) != 853 or len(a) != 1005 or (check_live and stats != summary["metrics"]):
        raise ValueError("Inconsistent scores")
    return dict(queries=len(a), scored=len(results), live_checked=check_live,
                top5_changes=wins, metrics=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--rrf", action="store_true")
    args = parser.parse_args()
    print(json.dumps(replay(not args.replay_only, args.rrf), indent=2))
