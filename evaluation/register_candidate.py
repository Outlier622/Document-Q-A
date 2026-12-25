"""Register the best individual validation checkpoint from step 37."""
from hashlib import sha256
from pathlib import Path

from evaluation.track_reranker import BASE, REGISTRY, TRAIN, connect, package, read


def register():
    runs = read(BASE / "ablation-v1.json")["runs"]
    name = max(runs, key=lambda k: runs[k]["result"]["metrics"]["ndcg@5"])
    report = runs[name]
    folder = TRAIN / "ablation-v1" / name
    if (report != read(folder / "results.json") or
            sha256((folder / "model.safetensors").read_bytes()).hexdigest() != report["weights_sha256"]):
        raise ValueError("Local checkpoint differs from the validated run")
    client, eid = connect()
    matches = [r for r in client.search_runs([eid]) if r.info.run_name == "37-" + name
               and r.info.status == "FINISHED" and
               r.data.metrics["ndcg_at_5"] == report["result"]["metrics"]["ndcg@5"]]
    if len(matches) != 1:
        raise ValueError("Expected one matching step 37 run")
    rid = matches[0].info.run_id
    if read(Path(client.download_artifacts(rid, "results.json"))) != report:
        raise ValueError("MLflow report mismatch")
    package(client, rid, folder, report["weights_sha256"], "candidate")
    version = client.get_model_version_by_alias(REGISTRY, "candidate")
    if version.run_id != rid or version.tags["weights_sha256"] != report["weights_sha256"]:
        raise ValueError("Registry verification failed")
    print(name, rid, version.version, version.tags["weights_sha256"])


if __name__ == "__main__":
    register()
