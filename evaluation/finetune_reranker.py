"""Fine-tune the pinned Cross-Encoder and verify its local export on QASPER dev."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from evaluation.train_reranker import (
    AUDIT, MODEL, REVISION, ROOT, SHA, collator, epoch, fit, load_pretrained,
    ranking_metrics, training_data, validation_data,
)

OUTPUT = ROOT / "training/finetuned-v1"


def export_and_verify(model, tokenizer, output, dev, cases, device, expected):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    saved = AutoModelForSequenceClassification.from_pretrained(
        output, local_files_only=True, use_safetensors=True).to(device)
    tok = AutoTokenizer.from_pretrained(output, local_files_only=True)
    state = saved.state_dict()
    if any(not torch.equal(state[key], value) for key, value in model.state_dict().items()):
        raise ValueError("Exported weights differ from the trained model")
    loader = DataLoader(dev, batch_size=10, shuffle=False, collate_fn=collator(tok))
    loss, logits = epoch(saved, loader, device)
    metrics = ranking_metrics(logits, cases)
    return dict(metrics=metrics, dev_loss=loss, identical_weights=True,
                delta_vs_in_memory={k: v-expected[k] for k, v in metrics.items()})


def run(output, *, device, epochs=1, batch_size=16, lr=1e-5, seed=32, mlflow=False):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu or use a CUDA torch build.")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_pretrained()
    train = training_data()
    dev, cases = validation_data()
    reference = json.loads((AUDIT.parent / "pretrained-check-v1.json").read_bytes())
    if (reference["weights_sha256"] != SHA or reference["dev_queries"] != len(cases)
            or reference["dev_pairs"] != len(dev)):
        raise ValueError("Step 31 baseline mismatch")
    initial = model.classifier.weight.detach().cpu().clone()
    backbone = model.bert.encoder.layer[0].attention.self.query.weight.detach().cpu().clone()
    params = dict(device=device, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    print("Full fine-tuning", params, len(train), "train pairs", flush=True)
    start = perf_counter()
    history = fit(model, tokenizer, train, dev, cases, **params)
    if (torch.equal(initial, model.classifier.weight.detach().cpu()) or
            torch.equal(backbone, model.bert.encoder.layer[0].attention.self.query.weight.detach().cpu())):
        raise RuntimeError("Classifier or encoder weights did not change")
    output.mkdir(parents=True, exist_ok=False)
    print("Reloading export for verification", flush=True)
    verified = export_and_verify(model, tokenizer, output, dev, cases, device, history[-1]["metrics"])
    report = dict(base_model=MODEL, revision=REVISION, base_sha256=SHA,
                  weights_sha256=sha256((output / "model.safetensors").read_bytes()).hexdigest(),
                  train_sha256=json.loads(AUDIT.read_bytes())["screened_sha256"],
                  train_pairs=len(train), dev_pairs=len(dev), dev_queries=len(cases),
                  torch=torch.__version__, hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None,
                  args=params, optimizer="AdamW", weight_decay=0.01, max_grad_norm=1.,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  history=history, reloaded=verified, pretrained_metrics=reference["metrics"],
                  delta_vs_step31={k: v-reference["metrics"][k] for k,v in verified["metrics"].items()},
                  elapsed_seconds=perf_counter()-start)
    data = json.dumps(report, indent=2, allow_nan=False)
    (output / "results.json").write_text(data, encoding="utf8")
    print(data)
    if mlflow:
        from evaluation.track_reranker import log_export
        log_export(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--mlflow", action="store_true", help="Track the verified export locally")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=32)
    run(**vars(parser.parse_args()))
