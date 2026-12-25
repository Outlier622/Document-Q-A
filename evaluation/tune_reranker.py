"""Staged single-seed dev search. No test data or production deployment."""
from hashlib import sha256
import json
import random

import torch

from evaluation.finetune_reranker import OUTPUT, export_and_verify
from evaluation.train_reranker import (
    AUDIT, ROOT, SHA, fit, load_pretrained, training_data, validation_data,
)

OUT = ROOT / "training/sweep-v1"
RATES = (2e-6, 5e-6, 1e-5, 2e-5)
BATCHES = (8, 16, 32)
SEED = 32
ORDER = ("ndcg@5", "mrr@5", "hit@5", "recall@5")


def best(rows):
    return max(rows, key=lambda r: tuple(r["metrics"][k] for k in ORDER))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def check_reference(ref, train_hash):
    if (ref["base_sha256"] != SHA or ref["train_sha256"] != train_hash
            or ref["args"] != dict(device="cuda", epochs=1, batch_size=16, lr=1e-5, seed=SEED)
            or ref["torch"] != torch.__version__ or ref["dev_queries"] != 853
            or sha256((OUTPUT / "model.safetensors").read_bytes()).hexdigest() != ref["weights_sha256"]):
        raise ValueError("Step 32 reference does not match this sweep")


def run(mlflow=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for comparison with step 32")
    train = training_data()
    dev, cases = validation_data()
    train_hash = json.loads(AUDIT.read_bytes())["screened_sha256"]
    ref = json.loads((AUDIT.parent / "finetuned-v1.json").read_bytes())
    check_reference(ref, train_hash)
    OUT.mkdir(exist_ok=True)

    def trial(lr, batch_size, epochs=1):
        folder = OUT / f"lr{lr:g}-bs{batch_size}-ep{epochs}"
        config = dict(lr=lr, batch_size=batch_size, epochs=epochs, seed=SEED, device="cuda")
        signature = dict(config=config, train_sha256=train_hash, base_sha256=SHA, torch=torch.__version__)
        cache = folder / "results.json"
        if cache.exists():
            saved = json.loads(cache.read_bytes())
            if saved["signature"] != signature:
                raise ValueError("Stale trial")
            return saved["rows"]
        print("Starting", config, flush=True)
        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = load_pretrained()
        folder.mkdir(exist_ok=True)
        rows = []

        def record(result):
            row = dict(result, lr=lr, batch_size=batch_size,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20)
            rows.append(row)
            print("Completed", lr, batch_size, row["epoch"], row["metrics"], flush=True)
            if best(rows) is row:
                model.save_pretrained(folder, safe_serialization=True)
                tokenizer.save_pretrained(folder)

        fit(model, tokenizer, train, dev, cases, eval_batch_size=10, on_epoch=record, **config)
        save(cache, dict(signature=signature, rows=rows))
        return rows

    prior = dict(ref["history"][0], lr=1e-5, batch_size=16, metrics=ref["reloaded"]["metrics"],
                 peak_mib=ref["peak_allocated_mib"], source="step32")
    rates = [prior if lr == 1e-5 else trial(lr, 16)[0] for lr in RATES]
    rate = best(rates)
    batches = [rate if bs == 16 else trial(rate["lr"], bs)[0] for bs in BATCHES]
    chosen = best(batches)
    # Restart from pretrained weights to keep the optimizer state across all three epochs.
    epochs = trial(chosen["lr"], chosen["batch_size"], 3)
    winner = best(epochs)
    folder = OUT / f"lr{winner['lr']:g}-bs{winner['batch_size']}-ep3"
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    verified = export_and_verify(model, tokenizer, OUT / "best", dev, cases, "cuda", winner["metrics"])
    if any(verified["delta_vs_in_memory"].values()):
        raise ValueError("Exported metrics differ from selected epoch")
    report = dict(seed=SEED, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  base_sha256=SHA, train_sha256=train_hash, train_pairs=len(train),
                  dev_queries=len(cases), dev_pairs=len(dev), evaluation_batch_size=10,
                  order=ORDER, learning_rates=rates, batches=batches, epochs=epochs,
                  selected=winner, verified=verified, pretrained=ref["pretrained_metrics"],
                  weights_sha256=sha256((OUT / "best/model.safetensors").read_bytes()).hexdigest())
    save(OUT / "results.json", report)
    if mlflow:
        from evaluation.track_reranker import log_sweep
        log_sweep()
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow", action="store_true", help="Track completed trials locally")
    run(**vars(parser.parse_args()))
