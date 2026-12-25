"""Paired dev-set uncertainty, sampling papers to keep related questions together."""
from collections import defaultdict
import json

import numpy as np

from evaluation.compare_retrievers import load_run


def paired(baseline="hybrid", candidate="rrf"):
    _, base = load_run(baseline)
    _, current = load_run(candidate)
    keys = ["hit@5", "recall@5", "mrr@5", "ndcg@5", "evidence@5"]
    groups = defaultdict(list)
    if base.keys() != current.keys():
        raise ValueError("Query sets differ")
    for qid, row in current.items():
        other = base[qid]
        if any(row[k] != other[k] for k in ("document_id", "excluded", "gold_passages")):
            raise ValueError(f"Unpaired question {qid}")
        if row["metrics"]:
            groups[row["document_id"]].append(
                [row["metrics"][k] - other["metrics"][k] for k in keys])
    counts = np.array([len(g) for g in groups.values()])
    sums = np.array([np.sum(g, axis=0) for g in groups.values()])
    rng = np.random.default_rng(21)
    samples = []
    for _ in range(100):
        ids = rng.integers(len(groups), size=(100, len(groups)))
        samples.append(sums[ids].sum(axis=1) / counts[ids].sum(axis=1)[:, None])
    intervals = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
    return dict(papers=len(groups), scored=int(counts.sum()), seed=21, draws=10000,
                comparison=("rrf minus weighted" if (candidate, baseline) == ("rrf", "hybrid")
                            else f"{candidate} minus {baseline}"),
                metrics={k: dict(delta=sums[:, i].sum()/counts.sum(),
                                 lower=intervals[0, i], upper=intervals[1, i])
                         for i, k in enumerate(keys)})


if __name__ == "__main__":
    print(json.dumps(paired(), indent=2))
