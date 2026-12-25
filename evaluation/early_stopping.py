"""Epoch-boundary recovery and best-dev export for the offline reranker."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import torch

from evaluation.finetune_reranker import export_and_verify
from evaluation.train_reranker import (
    AUDIT, ROOT, SHA, fit, load_pretrained, training_data, validation_data,
)

OUT = ROOT / "training/early-stop-v1"
METRIC = "ndcg@5"


class Checkpoint:
    def __init__(self, path, config, *, resume=False, pause_after=None):
        self.path, self.config = path, config
        self.resume, self.pause_after = resume, pause_after
        self.patience, self.delta = config["patience"], config["min_delta"]
        if self.patience < 1 or not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("Invalid patience or minimum improvement")
        self.best, self.best_epoch, self.bad = None, 0, 0
        self.best_score = -math.inf

    @property
    def stopped(self):
        return self.bad >= self.patience

    def restore(self, model, optimizer, generator):
        if not self.resume:
            if self.path.exists():
                raise FileExistsError("Existing checkpoint: use --resume or another output")
            return []
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["config"] != self.config:
            raise ValueError("Checkpoint configuration or data mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        self.best = state["best"]
        self.best_score, self.best_epoch, self.bad = state["monitor"]
        generator.set_state(state["shuffle"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        print("Restored epoch", len(state["history"]), "best", self.best_epoch, flush=True)
        return state["history"]

    def save(self, model, optimizer, generator, history):
        row = history[-1]
        value = row["metrics"][METRIC]
        if not math.isfinite(value):
            raise ValueError("Invalid monitored metric")
        if value > self.best_score + self.delta:
            self.best_score, self.best_epoch, self.bad = value, row["epoch"], 0
            self.best = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}
        else:
            self.bad += 1
        state = dict(config=self.config, history=history, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), best=self.best,
                     monitor=(self.best_score, self.best_epoch, self.bad),
                     shuffle=generator.get_state(), python_rng=random.getstate(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None)
        tmp = self.path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self.path)
        print("Saved epoch", row["epoch"], METRIC, value, "best", self.best_epoch,
              "bad epochs", self.bad, flush=True)
        return self.stopped or row["epoch"] == self.pause_after


def run(output, resume, pause_after, patience, min_delta, mlflow=False, **args):
    if pause_after is not None and not 0 < pause_after < args["epochs"]:
        raise ValueError("Pause after a positive epoch before the final epoch")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    random.seed(args["seed"])
    torch.manual_seed(args["seed"])
    model, tokenizer = load_pretrained()
    train = training_data()
    dev, cases = validation_data()
    config = dict(**args, patience=patience, min_delta=min_delta, metric=METRIC,
                  torch=str(torch.__version__), base_sha256=SHA, eval_batch_size=10,
                  train_sha256=json.loads(AUDIT.read_bytes())["screened_sha256"],
                  dev_sha256=sha256(json.dumps(dev.rows, sort_keys=True).encode()).hexdigest())
    checkpoint = Checkpoint(output / "last.pt", config, resume=resume, pause_after=pause_after)
    history = fit(model, tokenizer, train, dev, cases, eval_batch_size=10, checkpoint=checkpoint,
                  **args)
    if not checkpoint.stopped and len(history) < args["epochs"]:
        print("Paused after epoch", len(history), flush=True)
        return
    model.load_state_dict(checkpoint.best)
    selected = history[checkpoint.best_epoch-1]
    print("Verifying best epoch", checkpoint.best_epoch, flush=True)
    verified = export_and_verify(model, tokenizer, output / "best", dev, cases,
                                 args["device"], selected["metrics"])
    if any(verified["delta_vs_in_memory"].values()):
        raise ValueError("Best export did not reproduce validation metrics")
    result = dict(config=config, train_pairs=len(train), dev_queries=len(cases), dev_pairs=len(dev),
                  history=history, early_stopped=checkpoint.stopped, best_epoch=checkpoint.best_epoch,
                  best_score=checkpoint.best_score, bad_epochs=checkpoint.bad, verified=verified,
                  weights_sha256=sha256((output / "best/model.safetensors").read_bytes()).hexdigest())
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print("Early stopped:", checkpoint.stopped, "best score:", checkpoint.best_score)
    if mlflow:
        from evaluation.track_reranker import log_export
        log_export(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--mlflow", action="store_true", help="Track the verified export locally")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--min-delta", type=float, default=0.)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after", type=int)
    run(**vars(parser.parse_args()))
