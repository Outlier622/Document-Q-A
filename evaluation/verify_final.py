"""Replay frozen rankings without GPU inference, optionally log the test run."""
import argparse
from hashlib import sha256
import json
from math import isfinite

from evaluation.compare_rerankers import KEYS, paired
from evaluation.track_reranker import ROOT, connect, REGISTRY

OUT = ROOT / "runs/final-reranker-v1"


def verify():
    from evaluation.final_reranker import METHODS, MODELS, dataset, chunks_for, gold, score, mean
    docs, _, labels, hashes = dataset()
    raw = (OUT / "rows.jsonl").read_bytes()
    summary = json.loads((OUT / "summary.json").read_bytes())
    if sha256(raw).hexdigest() != summary["rows_sha256"] or hashes != summary["sha256"]:
        raise ValueError("Result digest mismatch")
    rows = list(map(json.loads, raw.splitlines()))
    by_id = {d.document_id: d for d in docs}
    for r in rows:
        q = labels.pop(r["question_id"])
        targets, reason = gold(q)
        if (q.document_id != r["document_id"] or sorted(targets) != r["gold_passages"]
                or reason != r["excluded"]):
            raise ValueError("Incorrect test label")
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"])
                   for c in chunks_for(by_id[q.document_id])}
        for n in METHODS:
            ids = r[n]["ranked"]
            if n in MODELS:
                pairs = list(zip(r["rrf"]["ranked"], r[n]["logits"], strict=True))
                if (not all(isfinite(v) for _, v in pairs) or
                        ids != [k for k, _ in sorted(pairs, key=lambda p: -p[1])]):
                    raise ValueError("Ranking mismatch")
            if r[n]["metrics"] != ({} if reason else score(ids, targets, mapping)):
                raise ValueError("Metric mismatch")
    valid = [r for r in rows if not r["excluded"]]
    if labels or len(valid) != summary["scored"]:
        raise ValueError("Incomplete scores")
    for n in METHODS:
        for k in KEYS:
            if summary[n][k] != mean(r[n]["metrics"][k] for r in valid):
                raise ValueError("Aggregate mismatch")
    if paired(valid, "pretrained", "mixed-32") != summary["paired_vs_pretrained"]:
        raise ValueError("Paired comparison mismatch")
    print("Verified", len(rows), "queries,", len(valid), "scored")
    print("Hit counts", {n: sum(r[n]["metrics"]["hit@5"] for r in valid) for n in METHODS})


def track():
    report = json.loads((OUT / "summary.json").read_bytes())
    client, eid = connect()
    if client.get_model_version(REGISTRY, "5").tags["weights_sha256"] != report["weights"]["mixed-32"]:
        raise ValueError("Wrong model version")
    digest = report["rows_sha256"]
    for run in client.search_runs([eid], filter_string=f"tags.rows_sha256 = '{digest}'"):
        if run.info.status == "FINISHED":
            print(run.info.run_id)
            return
    rid = client.create_run(eid, run_name="39-mixed-32-test", tags={
        "split": "test", "dataset": report["dataset"], "rows_sha256": digest}).info.run_id
    try:
        for n in ("bm25", "bge", "rrf", "pretrained", "mixed-32"):
            for key, value in report[n].items():
                client.log_metric(rid, n + "." + key.replace("@", "_at_"), value)
        client.log_param(rid, "version", 5)
        client.log_param(rid, "scored", report["scored"])
        client.log_dict(rid, report, "results.json")
        client.set_terminated(rid)
    except Exception:
        client.set_terminated(rid, status="FAILED")
        raise
    print(rid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track-only", action="store_true")
    if parser.parse_args().track_only:
        track()
    else:
        verify()
