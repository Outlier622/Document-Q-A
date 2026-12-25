"""Frozen QASPER250-v1 ranking evaluation. No model selection or generation."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from time import perf_counter

import torch
from sentence_transformers import SentenceTransformer

from app.services.qa_index import BGE, BGE_SHA, MIXED, MIXED_SHA
from app.services.hybrid_index import rrf
from app.services.bm25 import BM25Index
from app.services.dense_index import DenseIndex
from evaluation.benchmark_rerankers import load, measure
from evaluation.compare_rerankers import KEYS, paired
from evaluation.fetch_reranker import PATH, SHA
from evaluation.fixed_baseline import FixedSplitter, window_document
from evaluation.records import Document, Question
from evaluation.retrieval_benchmark import ROOT, prepare_chunks, gold, score, mean, percentile
from evaluation.split_qasper import MANIFEST

DATA = ROOT / "qasper250-v1"
OUT = ROOT / "runs/final-reranker-v1"
MODELS = {"pretrained": (PATH, SHA), "mixed-32": (MIXED, MIXED_SHA)}
METHODS = ("bm25", "bge", "rrf", *MODELS)


def dataset():
    lock = json.loads(MANIFEST.with_name("qasper250-v1.json").read_bytes())
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    raw = {}
    for key in ("documents", "inputs", "gold"):
        data = (DATA / (key + ".jsonl")).read_bytes()
        if sha256(data).hexdigest() != lock["sha256"][key]:
            raise ValueError("Frozen dataset changed")
        raw[key] = data.splitlines()
    docs = [Document.model_validate_json(x) for x in raw["documents"]]
    ids = {d.document_id for d in docs}
    if (len(ids) != len(docs) or not ids <= set(splits["test"]["document_ids"])
            or any(ids.intersection(splits[s]["document_ids"]) for s in ("train", "dev"))):
        raise ValueError("Invalid paper split")
    groups, labels = defaultdict(list), {}
    for x in raw["inputs"]:
        item = json.loads(x)
        groups[item["document_id"]].append(item)
    for x in raw["gold"]:
        q = Question.model_validate_json(x)
        labels[q.question_id] = q
    if set(groups) != ids or len(labels) != 250 or len(raw["inputs"]) != 250:
        raise ValueError("Incomplete test")
    for x in raw["inputs"]:
        item = json.loads(x)
        q = labels[item["question_id"]]
        if (q.document_id, q.question) != (item["document_id"], item["question"]):
            raise ValueError("Mismatched reference")
    return docs, groups, labels, lock["sha256"]


def chunks_for(doc):
    _, positions, text = window_document(doc, FixedSplitter())
    spans = []
    for p in doc.passages:
        pid = p.passage_id
        if pid in positions:
            a, b = positions[pid]
            section = pid.rsplit(":p", 1)[0] if p.kind == "paragraph" else pid
            spans.append(dict(start=a, end=b, pid=pid, section=section, heading=p.kind == "heading"))
    return prepare_chunks(doc.document_id, text, spans)


def run():
    start = perf_counter()
    docs, groups, labels, hashes = dataset()
    if sha256((BGE / "model.safetensors").read_bytes()).hexdigest() != BGE_SHA:
        raise ValueError("BGE checksum mismatch")
    encoder = SentenceTransformer(str(BGE), device="cuda", local_files_only=True)
    models = {n: load(*args) for n, args in MODELS.items()}
    rows = []
    print("papers", len(docs), flush=True)
    for doc in docs:
        chunks = chunks_for(doc)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        texts = {c.metadata["chunk_id"]: c.page_content for c in chunks}
        indexes = {"bm25": BM25Index(chunks), "bge": DenseIndex(chunks, encoder)}
        for item in groups[doc.document_id]:
            query = item["question"]
            row = dict(document_id=doc.document_id, question_id=item["question_id"])
            hits = {}
            for name, index in indexes.items():
                hits[name] = [(c.metadata["chunk_id"], float(s))
                              for c, s in index.similarity_search_with_score(query, 10)]
                row[name] = dict(ranked=[k for k, _ in hits[name]])
            ids = [k for k, _ in rrf(hits["bm25"], hits["bge"], k=10)]
            row["rrf"] = dict(ranked=ids)
            passages = [texts[k] for k in ids]
            for n in (reversed(models) if len(rows) % 2 else models):
                if not rows:
                    measure(*models[n], query, passages, ids)
                row[n] = measure(*models[n], query, passages, ids)
            targets, reason = gold(labels.pop(item["question_id"]))
            row.update(excluded=reason, gold_passages=sorted(targets))
            for n in METHODS:
                ranked = row[n]["ranked"]
                if n in models and sorted(ranked) != sorted(ids):
                    raise ValueError("Candidate mismatch")
                row[n]["metrics"] = {} if reason else score(ranked, targets, mapping)
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), round(perf_counter()-start, 2), flush=True)
    if labels:
        raise ValueError("Incomplete rankings")
    scored = [r for r in rows if not r["excluded"]]
    report = dict(dataset=DATA.name, sha256=hashes, papers=len(docs), questions=len(rows),
                  scored=len(scored), excluded=Counter(r["excluded"] for r in rows if r["excluded"]),
                  weights=dict(bge=BGE_SHA, **{n: v[1] for n,v in MODELS.items()}),
                  gpu=torch.cuda.get_device_name(), seconds=perf_counter()-start,
                  paired_vs_pretrained=paired(scored, "pretrained", "mixed-32"))
    for n in METHODS:
        report[n] = {k: mean(r[n]["metrics"][k] for r in scored) for k in KEYS}
        if n in models:
            times = [r[n]["ms"] for r in rows]
            report[n].update(mean_ms=mean(times), p95_ms=percentile(times, 95))
    OUT.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r)+"\n" for r in rows).encode()
    (OUT / "rows.jsonl").write_bytes(raw)
    report["rows_sha256"] = sha256(raw).hexdigest()
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
