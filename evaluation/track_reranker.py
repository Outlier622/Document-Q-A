"""Project-local MLflow tracking, history import and versioned CPU inference."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import time

from evaluation.fetch_reranker import PATH, MODEL
from evaluation.qasper import ROOT

HOME = ROOT.parents[2] / ".tools" / "mlflow"
BASE = Path(__file__).parent / "baselines"
TRAIN = ROOT / "training"
EXPERIMENT = "QASPER Reranker"
REGISTRY = "DocumentQA-CrossEncoder"
FILES = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.txt")


def connect(home=HOME):
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import mlflow

    home.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (home / "tracking.db").resolve().as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    eid = experiment.experiment_id if experiment else client.create_experiment(
        EXPERIMENT, artifact_location=(home / "artifacts").resolve().as_uri())
    return client, eid


def metrics(row):
    values = {k.replace("@", "_at_"): v for k, v in row["metrics"].items()}
    values.update({k: row[k] for k in ("train_loss", "dev_loss", "train_seconds",
                  "validation_seconds", "updates", "peak_mib") if k in row})
    return values


def package(client, run_id, folder, digest, alias):
    import mlflow
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, ColSpec

    with TemporaryDirectory(dir=HOME) as tmp:
        source = Path(tmp) / "encoder"
        source.mkdir()
        for name in FILES:
            shutil.copyfile(folder / name, source / name)
        if sha256((source / FILES[0]).read_bytes()).hexdigest() != digest:
            raise ValueError("Model does not match reported weights")
        dest = Path(tmp) / "model"
        mlflow.pyfunc.save_model(
            path=str(dest), python_model=str(Path(__file__).with_name("mlflow_predict.py")),
            artifacts={"encoder": str(source)},
            signature=ModelSignature(inputs=Schema([ColSpec("string", "query"),
                                                     ColSpec("string", "passage")]),
                                     outputs=Schema([ColSpec("double")])),
            pip_requirements=["torch==2.7.1", "transformers==4.53.2", "pandas==2.3.1"])
        client.log_artifacts(run_id, str(dest), artifact_path="model")
    if not client.search_registered_models(filter_string=f"name = '{REGISTRY}'"):
        client.create_registered_model(REGISTRY)
    versions = client.search_model_versions(f"name = '{REGISTRY}'")
    version = next((v for v in versions if v.run_id == run_id), None)
    if not version:
        uri = client.get_run(run_id).info.artifact_uri.rstrip("/") + "/model"
        version = client.create_model_version(REGISTRY, uri, run_id=run_id,
                                               tags={"weights_sha256": digest})
    if alias:
        client.set_registered_model_alias(REGISTRY, alias, version.version)
    client.set_tag(run_id, "registry_version", str(version.version))


def record(client, eid, name, report, params, rows, selected, folder=None, alias=None):
    from mlflow.entities import Metric, Param

    key = sha256(json.dumps([name, report], sort_keys=True).encode()).hexdigest()
    prior = client.search_runs([eid], filter_string=f"tags.import_key = '{key}'")
    for run in prior:
        if run.info.status == "FINISHED":
            print("Already logged", name, run.info.run_id, flush=True)
            return run.info.run_id
    run_id = client.create_run(eid, run_name=name, tags={
        "import_key": key, "dataset": "QASPER", "split": "dev", "base_model": MODEL,
        "selected_epoch": str(selected["epoch"])}).info.run_id
    try:
        timestamp = int(time()*1000)
        points = [Metric(k, float(v), timestamp, row["epoch"])
                  for row in rows for k, v in metrics(row).items()]
        points.extend(Metric("selected_" + k, float(v), timestamp, selected["epoch"])
                      for k, v in metrics(selected).items() if "_at_" in k)
        client.log_batch(run_id, metrics=points, params=[Param(k, str(v)) for k,v in params.items()])
        client.log_dict(run_id, report, "results.json")
        if folder:
            package(client, run_id, folder, report["weights_sha256"], alias)
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    print("Logged", name, run_id, flush=True)
    return run_id


def read(path):
    return json.loads(path.read_bytes())


def log_export(output, name=None, alias=None, connection=None):
    if name is None:
        name = {TRAIN / "finetuned-v1": "32-finetuned",
                TRAIN / "early-stop-v1": "34-early-stop"}.get(output.resolve(), output.name)
    client, eid = connection or connect()
    report = read(output / "results.json")
    rows = report["history"]
    early = "best_epoch" in report
    selected = rows[report["best_epoch"]-1] if early else rows[-1]
    params = dict(report["config"] if early else report["args"])
    for key in ("train_pairs", "dev_pairs", "dev_queries", "train_sha256", "torch",
                "early_stopped", "optimizer", "weight_decay", "max_grad_norm"):
        if key in report:
            params[key] = report[key]
    return record(client, eid, name, report, params, rows, selected,
                  output / "best" if early else output, alias)


def import_history():
    conn = connect()
    client, eid = conn
    ref = read(BASE / "pretrained-check-v1.json")
    row = dict(ref, epoch=0)
    record(client, eid, "31-pretrained", ref,
           {k: ref[k] for k in ("revision", "device", "batch_size", "dev_queries", "torch")},
           [row], row, PATH, "pretrained")
    log_export(TRAIN / "finetuned-v1", "32-finetuned", "first-tune", conn)
    log_sweep(conn)
    log_export(TRAIN / "early-stop-v1", "34-early-stop", "early-stop", conn)
    print("Experiment", eid, HOME)


def log_sweep(connection=None):
    client, eid = connection or connect()
    sweep = read(TRAIN / "sweep-v1/results.json")
    for path in sorted((TRAIN / "sweep-v1").glob("lr*/results.json")):
        trial = read(path)
        rows = trial["rows"]
        sig = trial["signature"]
        params = dict(sig["config"], torch=sig["torch"], train_sha256=sig["train_sha256"],
                      eval_batch_size=sweep["evaluation_batch_size"])
        chosen = rows == sweep["epochs"]
        report = dict(trial, weights_sha256=sweep["weights_sha256"]) if chosen else trial
        selected = sweep["selected"] if chosen else rows[-1]
        record(client, eid, "33-" + path.parent.name, report, params, rows, selected,
               TRAIN / "sweep-v1/best" if chosen else None, "tuned" if chosen else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Log one completed fine-tune or early-stop run")
    args = parser.parse_args()
    if args.output:
        log_export(args.output)
    else:
        import_history()
