"""Validate and combine non-overlapping live benchmark runs."""
import argparse
import json
from pathlib import Path

from evaluation.run_benchmark import cases, summarize, SETS


def combine(runs, out):
    config = None
    results = {}
    expected = {(inp["question_id"], e): (subset, inp) for subset, _, inp, _ in cases()
                for e in ("rag", "agent")}
    for run in runs:
        settings = json.loads((run / "config.json").read_text(encoding="utf8"))
        settings.pop("limit", None)
        if settings["mode"] != "live" or config is not None and config != settings:
            raise ValueError("Incompatible runs")
        config = settings
        for line in (run / "predictions.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            key = (r["question_id"], r["engine"])
            subset, inp = expected[key]
            if (key in results or r["mode"] != "live" or r["subset"] != subset
                    or any(r[k] != v for k, v in inp.items())):
                raise ValueError(f"Duplicate or mismatched record {key}")
            results[key] = r
    if results.keys() != expected.keys():
        raise ValueError(f"Missing {len(expected.keys() - results.keys())} records")
    rows = [results[k] for k in expected]
    report = {"mode": "live"}
    for engine in ("rag", "agent"):
        report[engine] = {}
        for name in ["all"] + [m.VERSION for m in SETS]:
            group = [r for r in rows if r["engine"] == engine and name in ("all", r["subset"])]
            summary = summarize(group)
            summary["known_cost_usd"] = sum(r.get("estimated_usd", 0) for r in group)
            summary["priced_rows"] = sum("estimated_usd" in r for r in group)
            summary["limit_reached"] = sum(bool(r.get("limit_reached")) for r in group)
            report[engine][name] = summary
    out.mkdir(exist_ok=False)
    config["runs"] = [run.name for run in runs]
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    combine(args.runs, args.out)
