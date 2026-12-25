"""Paired, interleaved GPU measurements on the fixed QASPER dev candidates."""
from hashlib import sha256
import json
from time import perf_counter

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluation.train_reranker import AUDIT, PATH, ROOT, validation_data
from evaluation.retrieval_benchmark import corpus, dev_questions, gold, score

OUT = ROOT / "runs/paired-rerank-v1"
NAMES = ("pretrained", "finetuned")


def load(path, expected):
    weights = path / "model.safetensors"
    if sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError("Weight checksum mismatch")
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model, tokenizer


@torch.inference_mode()
def measure(model, tokenizer, query, texts, ids):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = perf_counter()
    inputs = tokenizer([query]*len(texts), texts, padding=True, truncation=True,
                       max_length=512, return_tensors="pt").to("cuda")
    logits = model(**inputs).logits[:, 0].tolist()
    ranked = sorted(zip(ids, logits, strict=True), key=lambda pair: -pair[1])
    torch.cuda.synchronize()
    elapsed = (perf_counter()-start)*1000
    return dict(ms=elapsed, extra_bytes=torch.cuda.max_memory_allocated()-resident,
                ranked=[key for key, _ in ranked], logits=logits)


def benchmark():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    data, cases = validation_data()
    ref, tuned = [json.loads((AUDIT.parent / name).read_bytes()) for name in
                  ("pretrained-check-v1.json", "early-stop-v1.json")]
    digest = sha256(json.dumps(data.rows, sort_keys=True).encode()).hexdigest()
    if digest != tuned["config"]["dev_sha256"]:
        raise ValueError("Dev input changed")
    paths = [PATH, ROOT / "training/early-stop-v1/best"]
    weights = dict(zip(NAMES, [ref["weights_sha256"], tuned["weights_sha256"]]))
    models = {n: load(path, weights[n]) for n, path in zip(NAMES, paths)}
    groups = dev_questions()
    questions = [q for uid in corpus() for q in groups[uid] if not gold(q)[1]]
    rows = []
    for i, (q, (ids, targets, mapping)) in enumerate(zip(questions, cases, strict=True)):
        batch = data.rows[i*10:(i+1)*10]
        if (len(ids) != 10 or targets != gold(q)[0] or
                any(p["query"] != q.question for p in batch)):
            raise ValueError("Candidate alignment error")
        args = q.question, [p["passage"] for p in batch], ids
        if not i:
            for _ in range(5):
                for name in NAMES:
                    measure(*models[name], *args)
        types = {r.kind for r in q.references}
        row = dict(document_id=q.document_id, question_id=q.question_id,
                   kind=next(iter(types)) if len(types) == 1 else "mixed",
                   evidence_count=len(targets), candidates=ids)
        for repeat in range(2):
            for name in (NAMES if (i+repeat)%2 == 0 else NAMES[::-1]):
                result = measure(*models[name], *args)
                if repeat == 0:
                    row[name] = dict(ranked=result["ranked"], logits=result["logits"],
                                     metrics=score(result["ranked"], targets, mapping),
                                     ms=[], extra_bytes=0)
                if row[name]["ranked"] != result["ranked"]:
                    raise ValueError("Nonrepeatable ranking")
                row[name]["ms"].append(result["ms"])
                row[name]["extra_bytes"] = max(row[name]["extra_bytes"], result["extra_bytes"])
        rows.append(row)
        if len(rows) % 100 == 0:
            print(len(rows), "queries", flush=True)
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                split="dev", questions=len(rows), dev_sha256=digest, weights=weights,
                parameter_bytes={n: sum(p.numel()*p.element_size() for p in m.parameters())
                                 for n, (m, _) in models.items()})
    OUT.mkdir(exist_ok=True)
    (OUT / "rows.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows),
                                    encoding="utf8")
    (OUT / "config.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(info)


if __name__ == "__main__":
    benchmark()
