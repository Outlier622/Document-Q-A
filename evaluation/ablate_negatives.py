"""Paired same-paper negative substitution on frozen QASPER train and dev data."""
from collections import defaultdict
from hashlib import sha256
import json
import random

import torch
from torch.utils.data import DataLoader

from evaluation.train_reranker import (
    AUDIT, ROOT, SHA, PairDataset, collator, epoch, load_pretrained, ranking_metrics,
    score, training_data, validation_data,
)
from time import perf_counter

OUT = ROOT / "training/ablation-v1"
SEEDS = (32, 33, 34)
ARMS = ("random", "mixed")


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def matched(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        kind = row.get("negative_type", "positive")
        if row["split"] != "train" or row["label"] != int(kind == "positive"):
            raise ValueError("Invalid training sample")
        groups[row["question_id"]][kind].append(row)
    rng = random.Random(37)
    slots = []
    for qid in sorted(groups):
        group = groups[qid]
        if len({(r["document_id"], r["query"]) for pool in group.values() for r in pool}) != 1:
            raise ValueError("Mismatched query")
        pools = [group[k] for k in ("positive", "random", "hard")]
        n = min(map(len, pools))
        slots.extend(zip(*(rng.sample(pool, n) for pool in pools), strict=True))
    replace = set(rng.sample(range(len(slots)), len(slots)//2))
    arms = {key: [] for key in ARMS}
    for i, (pos, rand, hard) in enumerate(slots):
        if len({r["passage_id"] for r in (pos, rand, hard)}) != 3:
            raise ValueError("Overlapping passages")
        arms["random"].extend([pos, rand])
        arms["mixed"].extend([pos, hard if i in replace else rand])
    if not slots:
        raise ValueError("No matched examples")
    return arms


def train_arm(arm, rows, seed, dev, cases, reference, dev_hash):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = OUT / f"{arm}-{seed}"
    config = dict(arm=arm, seed=seed, batch_size=32, lr=2e-6, epochs=1, eval_batch_size=10,
                  train_sha256=digest(rows), base_sha256=SHA, dev_sha256=dev_hash,
                  train_pairs=len(rows), dev_queries=len(cases), torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), optimizer="AdamW", weight_decay=.01,
                  max_grad_norm=1.)
    cache = folder / "results.json"
    if cache.exists():
        if json.loads(cache.read_bytes())["config"] != config:
            raise ValueError("Stale ablation cache")
        return
    print("Starting", arm, seed, len(rows), flush=True)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_pretrained()
    model.cuda()
    batches = DataLoader(PairDataset(rows), batch_size=config["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed), collate_fn=collator(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.01)
    start = perf_counter()
    train_loss, _ = epoch(model, batches, "cuda", optimizer)
    train_seconds = perf_counter()-start
    print("Training complete", train_loss, flush=True)
    folder.mkdir(exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True)
    tokenizer.save_pretrained(folder)
    del model, optimizer
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    start = perf_counter()
    loader = DataLoader(dev, batch_size=10, shuffle=False, collate_fn=collator(tokenizer))
    loss, logits = epoch(model, loader, "cuda")
    result = dict(epoch=1, updates=len(batches), train_loss=train_loss, dev_loss=loss,
                  metrics=ranking_metrics(logits, cases), train_seconds=train_seconds,
                  validation_seconds=perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    scores = []
    for i, ((ids, targets, mapping), ref) in enumerate(zip(cases, reference, strict=True)):
        ordered = sorted(zip(ids, logits[i*10:i*10+10], strict=True), key=lambda pair: -pair[1])
        ranked = [p for p, _ in ordered]
        scores.append(dict(question_id=ref["question_id"], document_id=ref["document_id"],
                           ranked=ranked, metrics=score(ranked, targets, mapping)))
    (folder / "scores.json").write_text(json.dumps(scores, allow_nan=False), encoding="utf8")
    report = dict(config=config, result=result, scores_sha256=digest(scores),
                  weights_sha256=sha256((folder / "model.safetensors").read_bytes()).hexdigest())
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(cache)
    print("Completed", arm, seed, result, flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Use the local CUDA torch environment")
    arms = matched(training_data().rows)
    dev, cases = validation_data()
    ref = json.loads((AUDIT.parent / "paired-rerank-v1.json").read_bytes())
    raw = (ROOT / "runs/paired-rerank-v1/rows.jsonl").read_bytes()
    if (sha256(raw).hexdigest() != ref["rows_sha256"] or digest(dev.rows) != ref["config"]["dev_sha256"]
            or SHA != ref["config"]["weights"]["pretrained"]):
        raise ValueError("Step 36 reference mismatch")
    reference = list(map(json.loads, raw.splitlines()))
    for case, row in zip(cases, reference, strict=True):
        if case[0] != row["candidates"]:
            raise ValueError("Candidate mismatch")
    OUT.mkdir(exist_ok=True)
    for arm, rows in arms.items():
        (OUT / f"{arm}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    for seed in SEEDS:
        for arm in ARMS:
            train_arm(arm, arms[arm], seed, dev, cases, reference, ref["config"]["dev_sha256"])


if __name__ == "__main__":
    main()
