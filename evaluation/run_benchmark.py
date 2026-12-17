"""Offline by default. --live enables calls to the configured Gemini model."""
import argparse
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from time import perf_counter

from evaluation import sample_qasper, abstention, reasoning
from evaluation.benchmark_scores import score, summarize
from evaluation.records import Document, Question

SETS = [sample_qasper, abstention, reasoning]


def cases():
    seen = set()
    result = []
    for module in SETS:
        lock = json.loads(module.LOCK.read_text(encoding="utf8"))
        parts = []
        for key in ("documents", "inputs", "gold"):
            raw = (sample_qasper.ROOT / module.VERSION / f"{key}.jsonl").read_bytes()
            if sha256(raw).hexdigest() != lock["sha256"][key]:
                raise ValueError(f"Invalid {module.VERSION}/{key}")
            parts.append(raw.splitlines())
        for d, i, g in zip(*parts, strict=True):
            doc = Document.model_validate_json(d)
            q = Question.model_validate_json(g)
            inp = json.loads(i)
            q.check_document(doc)
            if doc.document_id in seen or inp != q.model_dump(include={"question_id", "document_id", "question"}):
                raise ValueError("Duplicate paper or incorrect input")
            seen.add(doc.document_id)
            result.append((module.VERSION, doc, inp, q))
    return sorted(result, key=lambda row: sample_qasper.rank(row[2]["question_id"]))


async def run(args):
    records = cases()
    if args.limit:
        records = records[:args.limit]
    engines = ["rag", "agent"] if args.engine == "both" else [args.engine]
    mode = "live" if args.live else "smoke"
    out = sample_qasper.ROOT / "runs" / (mode + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out.mkdir(parents=True)
    print(out, flush=True)
    os.environ.update(STORAGE_BACKEND="local", DATABASE_BACKEND="sqlite",
                      SQLITE_DATABASE_PATH=str(out/"scratch.db"), DOCUMENT_PROCESSING_MODE="sync")
    from evaluation.benchmark_engines import Engines
    runner = Engines(args.live)
    cfg = runner.config
    config = dict(vars(args), mode=mode, model=os.getenv("LLM_MODEL", "gemini-2.5-flash") if args.live else "fixture",
                  embedding=cfg.HUGGINGFACE_EMBEDDING_MODEL if args.live else "fixture",
                  chunk_size=cfg.CHUNK_SIZE, overlap=cfg.CHUNK_OVERLAP, agent_k=cfg.AGENT_TOP_K,
                  rag_k=5, sets=[m.VERSION for m in SETS])
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    rows = []
    with (out/"predictions.jsonl").open("w", encoding="utf8") as stream:
        for subset, doc, inp, gold in records:
            start = perf_counter()
            try:
                store = runner.index(doc)
                index_ms = (perf_counter()-start)*1000
                failure = None
            except Exception as exc:
                failure = type(exc).__name__
            for engine in engines:
                row = dict(**inp, engine=engine, subset=subset, mode=mode)
                if failure:
                    row["error"] = "index:" + failure
                else:
                    row["index_ms"] = index_ms
                    try:
                        prediction = await runner.ask(engine, store, inp["document_id"], inp["question"])
                        row.update(prediction)
                        ids = {pid for chunk in row["chunks"] for pid in chunk["passages"]}
                        if args.live:
                            row.update(score(gold, row["answer"], ids))
                            if args.input_rate is not None and row["input_tokens"] is not None:
                                row["estimated_usd"] = (args.input_rate * row["input_tokens"] +
                                                        args.output_rate * row["output_tokens"]) / 1e6
                    except Exception as exc:
                        row["error"] = type(exc).__name__
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
    report = {"mode": mode}
    for engine in engines:
        report[engine] = {}
        for name in ["all"] + config["sets"]:
            group = [r for r in rows if r["engine"] == engine and name in ("all", r["subset"])]
            if group:
                report[engine][name] = summarize(group)
        print(engine, report[engine]["all"]["succeeded"], "/", len(records))
    (out/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    if any("error" in r for r in rows):
        raise SystemExit("Some cases failed; see predictions.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--engine", choices=["both", "agent", "rag"], default="both")
    parser.add_argument("--limit", type=int)
    for side in ("input", "output"):
        parser.add_argument(f"--{side}-rate", type=float, help="USD per million tokens")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if (args.input_rate is None) != (args.output_rate is None) or min(args.input_rate or 0, args.output_rate or 0) < 0:
        parser.error("Supply both nonnegative rates or neither")
    asyncio.run(run(args))
