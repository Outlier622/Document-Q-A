"""Check all sweep rows, optionally combining the two CSVs without recomputing embeddings."""
import argparse
import csv
import json
from pathlib import Path

from evaluation.chunk_sweep import grid, REPORT


def read_results(paths):
    rows = {}
    prior = json.loads(REPORT.with_name("structure-dev-v1.json").read_bytes())
    for path in paths:
        with path.open(encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                size = int(r["size"])
                rate = int(r["overlap_pct"])
                threshold = float(r["threshold"]) if r["threshold"] else None
                key = (r["strategy"], size, rate, threshold)
                n = int(r["evidence"])
                intact = int(r["intact"])
                visible = int(r["visible"])
                if (key in rows or n != prior["evidence"] or not 0 <= visible <= intact <= n
                        or int(r["overlap_chars"]) != size * rate // 100
                        or not 0 <= int(r["truncated"]) <= int(r["windows"])
                        or float(r["visible_rate"]) != round(visible/n, 6)
                        or float(r["intact_rate"]) != round(intact/n, 6)):
                    raise ValueError(f"Invalid row {key}")
                rows[key] = r
    if set(rows) != set(grid()):
        raise ValueError("Incomplete or unexpected grid")
    for name, old in prior["results"].items():
        rate = 20 if name in ("fixed", "recursive") else 0
        threshold = prior["threshold"] if name == "semantic" else None
        r = rows[name, prior["max_chars"], rate, threshold]
        if (int(r["intact"]), int(r["windows"])) != (old["intact"], old["windows"]):
            raise ValueError(f"Step 16 mismatch: {name}")
    return [rows[k] for k in grid()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = read_results(args.files)
    if args.out:
        with args.out.open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
    print("Verified", len(results), "settings and four previous baselines")

