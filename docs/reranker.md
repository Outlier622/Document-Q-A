# Step 23 — Pretrained cross-encoder

QASPER dev, single-paper retrieval. Reuse the saved top 10 from BM25 and BGE-small, fuse with RRF (constant 60), then score all ten fused candidates per query with cross-encoder/ms-marco-MiniLM-L-6-v2. Each pair shares a 512-token limit. Higher logits rank first, ties retain RRF order. No training or answer generation.

| Stage | Hit@1 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| RRF | .28839 | .67995 | .48058 | .43554 | .38481 |
| Reranked | .32356 | .71981 | .52090 | .46864 | .42550 |

Across 853 scored questions, 73 gained a top-five hit and 39 lost one. The net improvement was 3.99 percentage points (95% paired bootstrap interval 1.55–6.40 points, 10,000 paper-level resamples, seed 21). Candidate membership was unchanged for all 1,005 queries. Reranking cannot recover evidence outside the candidate set.

The extra CPU stage averaged 303.19 ms per query (p95 391.37 ms) over 10,050 pairs, excluding retrieval, model loading and generation. These are single-run timings. See [results](../evaluation/baselines/rerank-dev-v1.json).

## Reproduction

With steps 18 and 22 rankings present, run in PowerShell from rag_llm.

```powershell
python -m evaluation.fetch_reranker
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:RAYON_NUM_THREADS='4'
python -m evaluation.rerank_benchmark
```

For live use, wrap a configured HybridIndex with RerankedIndex(hybrid, LocalCrossEncoder(PATH), depth=10) from app.services.reranker using PATH from evaluation.fetch_reranker. Reuse the model across queries. The benchmark replays cached candidates. FastAPI defaults remain unchanged.
