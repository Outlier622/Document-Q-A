"""Offline PyTorch pair training and fixed-candidate QASPER dev evaluation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from evaluation.compare_retrievers import load_run, validate
from evaluation.fetch_reranker import MODEL, PATH, REVISION, SHA
from evaluation.retrieval_benchmark import ROOT, corpus, dev_questions, gold, prepare_chunks, mean, score
from evaluation.split_qasper import MANIFEST

AUDIT = Path(__file__).parent / "baselines/train-audit-v1.json"


class PairDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return row["query"], row["passage"], row["label"]


def training_data():
    raw = (ROOT / "training/train-screened-v1.jsonl").read_bytes()
    audit = json.loads(AUDIT.read_bytes())
    if sha256(raw).hexdigest() != audit["screened_sha256"]:
        raise ValueError("Training file differs from the step 29 audit")
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    allowed = set(splits["train"]["document_ids"])
    if any(allowed.intersection(splits[s]["document_ids"]) for s in ("dev", "test")):
        raise ValueError("Overlapping paper splits")
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != audit["screened_rows"] or any(
            r["split"] != "train" or r["document_id"] not in allowed or r["label"] not in (0, 1)
            or r["pair_tokens"] > 512 for r in rows):
        raise ValueError("Invalid train pairs")
    return PairDataset(rows)


def validation_data():
    summary, saved = load_run("rrf-bge-small")
    groups = dev_questions()
    rows, cases = [], []
    for uid, (text, spans) in corpus().items():
        chunks = prepare_chunks(uid, text, spans)
        docs = {c.metadata["chunk_id"]: c.page_content for c in chunks}
        mapping = {c.metadata["chunk_id"]: set(c.metadata["passages"]) for c in chunks}
        for q in groups[uid]:
            row = saved[q.question_id]
            validate(row, q, mapping)
            targets, reason = gold(q)
            if reason:
                continue
            ids = row["ranked"]
            if len(ids) != min(10, len(mapping)):
                raise ValueError("Incomplete candidate set")
            cases.append((ids, targets, mapping))
            rows.extend(dict(query=q.question, passage=docs[key], label=int(bool(mapping[key] & targets)))
                        for key in ids)
    if len(cases) != 853 or summary["split"] != "dev":
        raise ValueError("Unexpected dev split")
    return PairDataset(rows), cases


def collator(tokenizer):
    def collate(batch):
        queries, passages, labels = zip(*batch)
        features = tokenizer(list(queries), list(passages), padding=True, truncation=True,
                             max_length=512, return_tensors="pt")
        return features, torch.tensor(labels, dtype=torch.float32)
    return collate


def epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.BCEWithLogitsLoss()
    total, count, scores = 0., 0, []
    with torch.set_grad_enabled(training):
        for features, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            features = {k: v.to(device) for k, v in features.items()}
            logits = model(**features).logits.squeeze(-1)
            loss = criterion(logits, labels.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            else:
                scores.extend(logits.detach().cpu().tolist())
            total += loss.item() * len(labels)
            count += len(labels)
    if not count:
        raise ValueError("Empty loader")
    return total / count, scores


def ranking_metrics(scores, cases):
    cursor, values = 0, defaultdict(list)
    for ids, targets, mapping in cases:
        pairs = zip(ids, scores[cursor:cursor+len(ids)], strict=True)
        ranked = [key for key, _ in sorted(pairs, key=lambda p: -p[1])]
        cursor += len(ids)
        result = score(ranked, targets, mapping)
        for key in ("hit@5", "recall@5", "mrr@5", "ndcg@5"):
            values[key].append(result[key])
    if not values or cursor != len(scores):
        raise ValueError("Candidate/logit mismatch")
    return {k: mean(v) for k, v in values.items()}


def fit(model, tokenizer, train, dev, cases, *, device, epochs, batch_size, lr, seed,
        eval_batch_size=None, on_epoch=None, checkpoint=None):
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid training parameters")
    model.to(device)
    options = dict(batch_size=batch_size, collate_fn=collator(tokenizer))
    batches = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options)
    validation = DataLoader(dev, shuffle=False, batch_size=eval_batch_size or batch_size,
                            collate_fn=options["collate_fn"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    history = [] if checkpoint is None else checkpoint.restore(model, optimizer, batches.generator)
    for number in range(len(history)+1, epochs+1):
        if checkpoint is not None and checkpoint.stopped:
            break
        start = perf_counter()
        train_loss, _ = epoch(model, batches, device, optimizer)
        elapsed = perf_counter()-start
        print("epoch", number, "train loss", train_loss, flush=True)
        dev_loss, logits = epoch(model, validation, device)
        history.append(dict(epoch=number, updates=len(batches), train_loss=train_loss,
                            dev_loss=dev_loss, metrics=ranking_metrics(logits, cases),
                            train_seconds=elapsed, validation_seconds=perf_counter()-start-elapsed))
        if on_epoch is not None:
            on_epoch(history[-1])
        if checkpoint is not None and checkpoint.save(model, optimizer, batches.generator, history):
            break
    return history


def load_pretrained():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if sha256((PATH / "model.safetensors").read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected pretrained weight checksum")
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        PATH, local_files_only=True, use_safetensors=True, output_loading_info=True)
    if any(info.values()):
        raise ValueError(f"Incomplete pretrained weights: {info}")
    if (model.config.num_labels != 1 or model.config.num_hidden_layers != 6
            or model.config.max_position_embeddings != 512
            or model.get_input_embeddings().num_embeddings != len(tokenizer)):
        raise ValueError("Unexpected Cross-Encoder configuration")
    return model, tokenizer


def gradient_probe(model, batch, device):
    """Run backward without an optimizer step and discard all gradients."""
    features, labels = batch
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(**{k: v.to(device) for k, v in features.items()}).logits.squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device))
        loss.backward()
        params = [p for p in model.parameters() if p.requires_grad]
        if not torch.isfinite(loss) or any(p.grad is None for p in params):
            raise ValueError("Invalid loss or disconnected trainable parameters")
        norm = nn.utils.clip_grad_norm_(params, float("inf"), error_if_nonfinite=True)
        if not norm.item():
            raise ValueError("Zero gradient")
        return dict(pairs=len(labels), loss=loss.item(), gradient_norm=norm.item())
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def pretrained_baseline(device, seed):
    model, tokenizer = load_pretrained()
    model.to(device)
    train = training_data()
    dev, cases = validation_data()
    batch = next(iter(DataLoader(train, batch_size=10, shuffle=True, collate_fn=collator(tokenizer),
                                 generator=torch.Generator().manual_seed(seed))))
    probe = gradient_probe(model, batch, device)
    print("Gradient check", probe, flush=True)
    loader = DataLoader(dev, batch_size=10, shuffle=False, collate_fn=collator(tokenizer))
    start = perf_counter()
    loss, scores = epoch(model, loader, device)
    metrics = ranking_metrics(scores, cases)
    reference = json.loads((AUDIT.parent / "rerank-dev-v1.json").read_bytes())
    expected = reference["rerank-bge-small"]["metrics"]
    delta = {k: v - expected[k] for k, v in metrics.items()}
    return dict(model=MODEL, revision=REVISION, weights_sha256=SHA, torch=torch.__version__,
                device=device, seed=seed, batch_size=10, gradient_probe=probe,
                parameters=sum(p.numel() for p in model.parameters()), weights_updated=False,
                dev_pairs=len(dev), dev_queries=len(cases), dev_loss=loss, metrics=metrics,
                delta_vs_step23=delta, validation_seconds=perf_counter()-start)


def main():
    from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pretrained", action="store_true",
                        help="Check local pretrained gradients and dev ranking without updates")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.check_pretrained:
        report = pretrained_baseline(args.device, args.seed)
        output = ROOT / "training/pretrained-check-v1.json"
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(json.dumps(report, indent=2))
        return
    tokenizer = AutoTokenizer.from_pretrained(PATH, local_files_only=True)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                        num_hidden_layers=1, num_attention_heads=2, num_labels=1,
                        pad_token_id=tokenizer.pad_token_id)
    model = BertForSequenceClassification(config)
    train = training_data()
    dev, cases = validation_data()
    print("train/dev pairs", len(train), len(dev), flush=True)
    initial = model.classifier.weight.detach().cpu().clone()
    history = fit(model, tokenizer, train, dev, cases, **vars(args))
    if torch.equal(initial, model.classifier.weight.detach().cpu()):
        raise RuntimeError("Classifier weights unchanged")
    report = dict(model="random-tiny-bert", tokenizer_revision=REVISION, torch=torch.__version__,
                  parameters=sum(p.numel() for p in model.parameters()), args=vars(args),
                  train_sha256=json.loads(AUDIT.read_bytes())["screened_sha256"],
                  train_pairs=len(train), dev_pairs=len(dev), dev_queries=len(cases),
                  weights_updated=True, history=history)
    output = ROOT / "training/tiny-bert-run-v1.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
