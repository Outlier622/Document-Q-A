"""Shared dev-only single-paper ranking protocol. No answer generation."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from time import perf_counter

from app.processing.structure_chunking import StructureSplitter
from app.services.bm25 import BM25Index
from evaluation.metrics import mean, percentile
from evaluation.qasper import ROOT
from evaluation.records import Question
from evaluation.split_qasper import MANIFEST
from evaluation.sweep_embeddings import corpus

KS = (1, 3, 5, 10)


def prepare_chunks(uid, text, spans):
    chunks = list(StructureSplitter(size=1000).split(text, spans))
    for c in chunks:
        m = c.metadata
        a, b = m["start_index"], m["end_index"]
        m.update(document_id=uid, chunk_id=f"{uid}:structure:1000:{a}",
                 passages=[s["pid"] for s in spans if s["start"] < b and s["end"] > a])
    return chunks


def gold(question):
    flags = {r.kind == "unanswerable" for r in question.references}
    if True in flags:
        return set(), "disputed" if len(flags) > 1 else "unanswerable"
    pids = {e.candidate_ids[0] for r in question.references for e in r.evidence
            if e.status == "unique"}
    return pids, None if pids else "no_unique_evidence"


def score(ranked, targets, passages):
    """Binary chunk relevance and a separate gold passage coverage measure."""
    if not targets or len(set(ranked)) != len(ranked):
        raise ValueError("Need targets and distinct ranked IDs")
    relevant = {key for key, pids in passages.items() if targets & pids}
    if not relevant or not targets <= set().union(*passages.values()):
        raise ValueError("Unmapped evidence")
    if not set(ranked) <= passages.keys():
        raise ValueError("Foreign chunk")
    metrics = {}
    for k in KS:
        top = ranked[:k]
        ranks = [i for i, key in enumerate(top, 1) if key in relevant]
        dcg = sum(1/log2(i+1) for i in ranks)
        ideal = sum(1/log2(i+1) for i in range(1, min(k, len(relevant))+1))
        covered = set().union(*(passages[key] for key in top))
        metrics.update({f"hit@{k}": int(bool(ranks)), f"recall@{k}": len(ranks)/len(relevant),
                        f"mrr@{k}": 1/ranks[0] if ranks else 0,
                        f"ndcg@{k}": dcg/ideal,
                        f"evidence@{k}": len(targets & covered)/len(targets)})
    return metrics


def dev_questions():
    membership = sha256()
    groups = defaultdict(list)
    for line in (ROOT / "normalized/dev.questions.jsonl").read_bytes().splitlines():
        q = Question.model_validate_json(line)
        membership.update(f"{q.document_id}\t{q.question_id}\n".encode())
        groups[q.document_id].append(q)
    if membership.hexdigest() != json.loads(MANIFEST.read_bytes())["splits"]["dev"]["membership_sha256"]:
        raise ValueError("Dev question membership mismatch")
    return groups


def evaluate(factory, name, config):
    documents, groups = corpus(), dev_questions()
    rows, build_ms = [], []
    digest = sha256()
    total = 0
    for uid, (text, spans) in documents.items():
        chunks = prepare_chunks(uid, text, spans)
        total += len(chunks)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for c in chunks:
            digest.update((c.metadata["chunk_id"] + "\0" + c.page_content + "\0").encode())
        started = perf_counter()
        index = factory(chunks)
        build_ms.append((perf_counter()-started)*1000)
        for q in groups[uid]:
            started = perf_counter()
            hits = index.similarity_search_with_score(q.question, k=max(KS))
            elapsed = (perf_counter()-started)*1000
            ranked = [c.metadata["chunk_id"] for c, _ in hits]
            targets, reason = gold(q)
            metrics = {} if reason else score(ranked, targets, mapping)
            rows.append(dict(document_id=uid, question_id=q.question_id, ranked=ranked,
                             scores=[float(s) for _, s in hits], gold_passages=sorted(targets),
                             excluded=reason, metrics=metrics, latency_ms=elapsed))
    if len(rows) != 1005 or total != 12561 or len(documents) != 281:
        raise ValueError("Unexpected step-16 corpus size")
    scored = [r["metrics"] for r in rows if r["metrics"]]
    times = [r["latency_ms"] for r in rows]
    summary = dict(engine=name, config=config, split="dev", scope="single-paper",
                   strategy="structure", size=1000, overlap=0, documents=len(documents),
                   chunks=total, chunk_sha256=digest.hexdigest(), questions=len(rows),
                   scored=len(scored), excluded=Counter(r["excluded"] for r in rows if r["excluded"]),
                   empty_results=sum(not r["ranked"] for r in rows),
                   metrics={m: mean(s[m] for s in scored) for m in scored[0]},
                   index_total_ms=sum(build_ms), mean_ms=mean(times),
                   p50_ms=percentile(times, 50), p95_ms=percentile(times, 95))
    return summary, rows


if __name__ == "__main__":
    config = {"k1": 1.5, "b": 0.75}
    summary, rows = evaluate(lambda docs: BM25Index(docs, **config), "bm25", config)
    out = ROOT / "runs" / "bm25-dev-v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))
