"""Offline integrity and scoring checks for the phase-one archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from evaluation.run_benchmark import cases, score, summarize, SETS

ROOT = Path(__file__).parent / "baselines" / "phase1-v1"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(rescore=False):
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    config = json.loads((ROOT / "config.json").read_bytes())
    summary = json.loads((ROOT / "summary.json").read_bytes())
    rows = [json.loads(line) for line in (ROOT / "predictions.jsonl").read_bytes().splitlines()]
    ids = {}
    for module in SETS:
        lock = json.loads(module.LOCK.read_bytes())
        for uid in lock["question_ids"]:
            check(uid not in ids, uid)
            ids[uid] = module.VERSION
    check(len(ids) == 273 and len(rows) == 546, "Wrong size")
    gold = {q.question_id: (doc, q) for _, doc, _, q in cases()} if rescore else {}
    for engine in ("rag", "agent"):
        part = [r for r in rows if r["engine"] == engine]
        check({r["question_id"] for r in part} == ids.keys(), engine)
        check(len({r["document_id"] for r in part}) == 273, "Duplicate paper")
        for r in part:
            key = r["question_id"]
            check(r["subset"] == ids[key] and r["mode"] == "live", key)
            cost = (r["input_tokens"] * config["input_rate"] +
                    r["output_tokens"] * config["output_rate"]) / 1e6
            check(cost == r["estimated_usd"], key)
            if rescore:
                doc, q = gold[key]
                check(doc.document_id == r["document_id"] and q.question == r["question"], key)
                hits = {pid for c in r["chunks"] for pid in c["passages"]}
                check(hits <= {p.passage_id for p in doc.passages}, key)
                for metric, value in score(q, r["answer"], hits).items():
                    check(r[metric] == value, f"{key} {metric}")
        for name in ["all", *config["sets"]]:
            group = [r for r in part if name in ("all", r["subset"])]
            metrics = summarize(group)
            metrics.update(known_cost_usd=metrics["estimated_usd"], priced_rows=len(group),
                           limit_reached=sum(r["limit_reached"] for r in group))
            check(metrics == summary[engine][name], f"{engine} {name}")
    print("Verified 546 records, both engines and all subsets. Rescored:", rescore)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true", help="Requires local locked datasets")
    verify(parser.parse_args().rescore)
