"""Run both local indexes and measure weighted or RRF retrieval."""
import argparse
import json
from pathlib import Path

from app.processing.structure_chunking import local_minilm
from app.services.hybrid_index import HybridIndex
from evaluation.qasper import ROOT
from evaluation.retrieval_benchmark import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rrf", action="store_true", help="Use reciprocal rank fusion with c=60")
    args = parser.parse_args()
    engine = "rrf" if args.rrf else "hybrid"
    encoder = local_minilm()
    options = dict(rrf_constant=60, depth=10) if args.rrf else dict(dense_weight=0.5, depth=10)
    config = dict(**options, fusion="rrf" if args.rrf else "min-max", model="sentence-transformers/all-MiniLM-L6-v2",
                  dimension=encoder.get_sentence_embedding_dimension(), device=str(encoder.device),
                  token_limit=encoder.max_seq_length, index="IndexFlatIP", k1=1.5, b=0.75)
    print(config, flush=True)
    count = 0

    def build(chunks):
        nonlocal count
        count += 1
        if count % 25 == 0:
            print("Paper", count, flush=True)
        return HybridIndex(chunks, encoder, **options)

    summary, rows = evaluate(build, engine, config)
    for name in ("bm25", "faiss"):
        ref = Path(__file__).parent / "baselines" / f"{name}-dev-v1.json"
        baseline = json.loads(ref.read_bytes())
        for key in ("chunk_sha256", "scored", "excluded", "questions", "strategy", "scope"):
            if baseline[key] != summary[key]:
                raise ValueError(f"{name} baseline mismatch: {key}")
    out = ROOT / "runs" / f"{engine}-dev-v1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rankings.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
