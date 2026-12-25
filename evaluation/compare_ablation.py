"""Compare matched negatives, averaging repeated seeds within each question."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from statistics import mean, stdev

from evaluation.ablate_negatives import ARMS, SEEDS, OUT, ROOT, AUDIT, digest, matched, training_data
from evaluation.compare_rerankers import paired, TESTS


def check_arms(arms):
    replaced = 0
    for a, b in zip(arms["random"], arms["mixed"], strict=True):
        if any(a[k] != b[k] for k in ("document_id", "question_id", "query", "label")):
            raise ValueError("Unmatched training rows")
        if a["label"] == 1:
            if a != b:
                raise ValueError("Changed positive")
        elif a["negative_type"] != "random":
            raise ValueError("Nonrandom control")
        elif b["negative_type"] == "hard":
            if b["passage_id"] == a["passage_id"]:
                raise ValueError("Overlapping negative")
            replaced += 1
        elif a != b:
            raise ValueError("Changed random control")
    a = arms["random"]
    if not a or replaced != len(a)//4 or sum(r["label"] for r in a)*2 != len(a):
        raise ValueError("Wrong class or substitution ratio")
    return dict(queries=len({r["question_id"] for r in a}), pairs=len(a),
                documents=len({r["document_id"] for r in a}), replaced=replaced,
                counts={name: Counter(r.get("negative_type", "positive") for r in rows)
                        for name, rows in arms.items()})


def average(values):
    return {k: mean(x[k] for x in values) for k in TESTS}


def compare():
    arms = matched(training_data().rows)
    design = check_arms(arms)
    ref = json.loads((AUDIT.parent / "paired-rerank-v1.json").read_bytes())
    raw = (ROOT / "runs/paired-rerank-v1/rows.jsonl").read_bytes()
    if sha256(raw).hexdigest() != ref["rows_sha256"]:
        raise ValueError("Step 36 reference mismatch")
    queries = list(map(json.loads, raw.splitlines()))
    runs, scores = {}, {}
    for name in ARMS:
        if list(map(json.loads, (OUT / f"{name}.jsonl").read_bytes().splitlines())) != arms[name]:
            raise ValueError("Saved arm mismatch")
        for seed in SEEDS:
            tag = f"{name}-{seed}"
            path = OUT / tag
            report = json.loads((path / "results.json").read_bytes())
            cfg = report["config"]
            rows = json.loads((path / "scores.json").read_bytes())
            if (cfg["arm"] != name or cfg["seed"] != seed or cfg["train_sha256"] != digest(arms[name])
                    or cfg["dev_sha256"] != ref["config"]["dev_sha256"]
                    or cfg["base_sha256"] != ref["config"]["weights"]["pretrained"]
                    or sha256((path / "model.safetensors").read_bytes()).hexdigest() != report["weights_sha256"]
                    or digest(rows) != report["scores_sha256"]):
                raise ValueError(f"Invalid run {tag}")
            for r, q in zip(rows, queries, strict=True):
                if (r["question_id"] != q["question_id"] or r["document_id"] != q["document_id"]
                        or sorted(r["ranked"]) != sorted(q["candidates"])):
                    raise ValueError("Mismatched dev examples")
            computed = average([r["metrics"] for r in rows])
            if any(abs(v-report["result"]["metrics"][k]) > 1e-10 for k,v in computed.items()):
                raise ValueError("Metric mismatch")
            scores[name, seed] = rows
            runs[tag] = report
    if len({digest({k:v for k,v in r["config"].items() if k not in ("arm","train_sha256","seed")})
            for r in runs.values()}) != 1:
        raise ValueError("Different training settings")

    per_query = []
    for i,q in enumerate(queries):
        row = dict(document_id=q["document_id"], question_id=q["question_id"])
        for name in ARMS:
            row[name] = dict(metrics=average([scores[name, seed][i]["metrics"] for seed in SEEDS]))
        per_query.append(row)
    means = {n: average([row[n]["metrics"] for row in per_query]) for n in ARMS}
    means["pretrained"] = {k:ref["overall"]["pretrained"][k] for k in TESTS}
    deltas = {str(s):{k:runs[f"mixed-{s}"]["result"]["metrics"][k]-
                       runs[f"random-{s}"]["result"]["metrics"][k] for k in TESTS} for s in SEEDS}
    return dict(design=design, runs=runs, means=means, delta_by_seed=deltas,
                paired_delta_sd={k:stdev(v[k] for v in deltas.values()) for k in TESTS},
                papers=len({r["document_id"] for r in per_query}), queries=len(queries),
                mixed_minus_random=paired(per_query, "random", "mixed"))


def log_runs(report):
    from evaluation.track_reranker import connect, record

    client, eid = connect()
    for name, run in report["runs"].items():
        row = run["result"]
        record(client, eid, "37-"+name, run, run["config"], [row], row)
    for arm in ARMS:
        row = dict(epoch=1, metrics=report["means"][arm])
        record(client, eid, "37-mean-"+arm, report, dict(arm=arm, seeds=str(SEEDS)), [row], row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow", action="store_true")
    result = compare()
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    if parser.parse_args().mlflow:
        log_runs(result)
    print(result["means"], result["mixed_minus_random"])
