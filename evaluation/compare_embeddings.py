"""Validate dense rankings against dev labels and replay the same RRF protocol."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from app.services.hybrid_index import rrf
from evaluation.compare_retrievers import load_run, validate
from evaluation.retrieval_benchmark import corpus, dev_questions, gold, score, prepare_chunks, mean
from evaluation.rrf_paired import paired

NAMES = ("faiss", "faiss-bge-small", "faiss-bge-base")


def metrics(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def compare():
    runs = {name: load_run(name) for name in ("bm25", *NAMES)}
    groups = dev_questions()
    digest = sha256()
    dense, hybrid = defaultdict(list), defaultdict(list)
    questions = set()
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for c in chunks:
            digest.update((c.metadata["chunk_id"] + "\0" + c.page_content + "\0").encode())
        for q in groups[uid]:
            key = q.question_id
            questions.add(key)
            targets, reason = gold(q)
            hits = {}
            for name, (_, rows) in runs.items():
                row = rows[key]
                values = validate(row, q, mapping)
                if name != "bm25" and len(row["ranked"]) != min(10, len(mapping)):
                    raise ValueError(f"Incomplete results for {key}")
                hits[name] = list(zip(row["ranked"], row["scores"], strict=True))
                if reason:
                    continue
                dense[name].append(values)
                if name != "bm25":
                    fused = rrf(hits["bm25"], hits[name], k=10, constant=60)
                    hybrid[name].append(score([pid for pid, _ in fused], targets, mapping))

    for name, (summary, rows) in runs.items():
        if (rows.keys() != questions or len(questions) != 1005 or len(dense[name]) != 853
                or digest.hexdigest() != summary["chunk_sha256"]
                or summary["metrics"] != metrics(dense[name])):
            raise ValueError(f"Run mismatch: {name}")
    replay = {name: metrics(hybrid[name]) for name in NAMES}
    prior = Path(__file__).parent / "baselines/rrf-dev-v1.json"
    if replay["faiss"] != json.loads(prior.read_bytes())["metrics"]:
        raise ValueError("MiniLM replay differs from step 21")
    return dict(questions=len(questions), scored=853, chunk_sha256=digest.hexdigest(),
                dense={name: runs[name][0] for name in NAMES},
                vector_bytes={name: runs[name][0]["config"]["dimension"] * 4 * runs[name][0]["chunks"]
                              for name in NAMES},
                rrf_replay=replay, paired_dense=[paired(a, b) for a, b in
                    [(NAMES[0], NAMES[1]), (NAMES[0], NAMES[2]), (NAMES[1], NAMES[2])]])


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))

