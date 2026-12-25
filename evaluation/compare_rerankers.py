"""Audit paired rankings and summarize dev-only model differences by paper."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite

import numpy as np

from evaluation.metrics import mean, percentile
from evaluation.track_reranker import BASE, ROOT

OUT = ROOT / "runs/paired-rerank-v1"
NAMES = ("pretrained", "finetuned")
KEYS = ("hit@1", "hit@5", "recall@5", "mrr@5", "ndcg@5", "evidence@5", "hit@10")
TESTS = ("hit@5", "recall@5", "mrr@5", "ndcg@5")


def validate(row):
    ids = row["candidates"]
    if len(ids) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected ten distinct candidates")
    for name in NAMES:
        r = row[name]
        ranked = sorted(zip(ids, r["logits"], strict=True), key=lambda pair: -pair[1])
        if (r["ranked"] != [k for k, _ in ranked] or len(r["ms"]) != 2
                or not all(isfinite(t) and t > 0 for t in r["ms"])
                or not all(isfinite(x) for x in r["logits"])):
            raise ValueError("Invalid ranking or measurement")
    if row[NAMES[0]]["metrics"]["hit@10"] != row[NAMES[1]]["metrics"]["hit@10"]:
        raise ValueError("Candidate recall changed")


def describe(rows):
    result = {n: {k: mean(r[n]["metrics"][k] for r in rows) for k in KEYS} for n in NAMES}
    transitions = defaultdict(int)
    for r in rows:
        a, b = [int(r[n]["metrics"]["hit@5"]) for n in NAMES]
        transitions[("neither", "lost", "gained", "both")[a+2*b]] += 1
    return dict(count=len(rows), hit_changes=dict(transitions), **result)


def paired(rows, baseline="pretrained", candidate="finetuned"):
    groups = defaultdict(list)
    for r in rows:
        groups[r["document_id"]].append(
            [r[candidate]["metrics"][k]-r[baseline]["metrics"][k] for k in TESTS])
    sizes = np.array([len(v) for v in groups.values()])
    sums = np.array([np.sum(v, axis=0) for v in groups.values()])
    rng = np.random.default_rng(36)
    observed = sums.sum(axis=0)
    samples, extreme = [], np.zeros(len(TESTS))
    for _ in range(100):
        ids = rng.integers(len(groups), size=(100, len(groups)))
        samples.append(sums[ids].sum(axis=1) / sizes[ids].sum(axis=1)[:, None])
        signs = rng.choice([-1, 1], size=ids.shape)
        extreme += (np.abs(signs @ sums) >= np.abs(observed)-1e-10).sum(axis=0)
    low, high = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
    p = (extreme+1)/10001
    order = np.argsort(p)
    adjusted = np.zeros_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return {k: dict(delta=observed[i]/len(rows), lower=low[i], upper=high[i],
                    p=p[i], holm_p=adjusted[i]) for i,k in enumerate(TESTS)}


def compare():
    raw = (OUT / "rows.jsonl").read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    config = json.loads((OUT / "config.json").read_bytes())
    if len(rows) != 853 or len({r["question_id"] for r in rows}) != 853 or config["split"] != "dev":
        raise ValueError("Unexpected question set")
    groups = defaultdict(list)
    for r in rows:
        validate(r)
        groups[r["kind"]].append(r)
        groups["single_evidence" if r["evidence_count"] == 1 else "multiple_evidence"].append(r)
    overall = describe(rows)
    costs = {}
    for n, filename in zip(NAMES, ("pretrained-check-v1", "early-stop-v1")):
        baseline = json.loads((BASE / f"{filename}.json").read_bytes())
        previous = baseline.get("verified", baseline)["metrics"]
        if (config["weights"][n] != baseline["weights_sha256"]
                or any(abs(overall[n][k]-v) > 1e-10 for k,v in previous.items())):
            raise ValueError(f"Baseline differs: {n}")
        times = [ms for r in rows for ms in r[n]["ms"]]
        costs[n] = dict(calls=len(times), mean_ms=mean(times), p50_ms=percentile(times, 50),
                        p95_ms=percentile(times, 95),
                        peak_extra_mib=max(r[n]["extra_bytes"] for r in rows)/2**20,
                        parameters_mib=config["parameter_bytes"][n]/2**20)
    return dict(config=config, rows_sha256=sha256(raw).hexdigest(), overall=overall, costs=costs,
                papers=len({r["document_id"] for r in rows}), seed=36, draws=10000,
                paired=paired(rows), groups={k: describe(v) for k,v in groups.items()})


def track(report):
    from evaluation.track_reranker import connect, record

    client, eid = connect()
    for n in NAMES:
        row = dict(epoch=0, metrics={**report["overall"][n], **report["costs"][n]})
        params = dict(weights_sha256=report["config"]["weights"][n], split="dev",
                      device=report["config"]["device"], dev_queries=report["overall"]["count"])
        record(client, eid, "36-" + n, report, params, [row], row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    result = compare()
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    if args.mlflow:
        track(result)
    print(json.dumps(result["paired"], indent=2))
