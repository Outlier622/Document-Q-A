# Step 24 — Retrieval quality and CPU cost

On QASPER dev, pretrained reranking produced the highest Hit@5 among eight timed pipelines. It put evidence in the first five chunks for 614 of 853 scored questions, up from 580 with BGE-small RRF. The extra 381.62 ms per query makes BGE-small alone a practical low-latency option. BM25 is cheapest for one-off indexing.

## Protocol

Single-paper retrieval over 281 papers and 12,561 structural chunks (size 1,000, overlap 0). All 1,005 queries contribute to timing. Scoring excludes 75 disputed, 60 unanswerable and 17 without uniquely mapped evidence. Hit measures any relevant chunk, recall measures the fraction of relevant chunks found. MRR rewards early first hits and nDCG rewards ranking multiple relevant chunks early. No generated answers or independent test data were used.

The first four rows cover BM25, MiniLM FAISS, equal min-max fusion and reciprocal rank fusion (constant 60) of those two. The final two combine BM25 with BGE-small, then optionally rerank ten candidates with MS MARCO MiniLM-L-6-v2. All quality columns are percentages.

| Pipeline | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | Mean ms | P95 ms | Build s | Build + queries s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 58.85 | 39.82 | 33.51 | 30.27 | 0.07 | 0.13 | 2.37 | 2.44 |
| faiss | 59.79 | 42.52 | 35.95 | 33.05 | 14.89 | 18.47 | 466.27 | 481.23 |
| hybrid | 62.25 | 43.89 | 39.31 | 34.84 | 14.91 | 18.38 | 466.84 | 481.82 |
| rrf | 64.48 | 45.64 | 41.10 | 36.27 | 13.19 | 18.94 | 424.64 | 437.90 |
| faiss-bge-base | 64.71 | 46.52 | 40.78 | 37.31 | 45.60 | 60.69 | 2931.16 | 2976.98 |
| faiss-bge-small | 67.17 | 47.48 | 41.40 | 37.37 | 14.84 | 18.00 | 742.14 | 757.06 |
| rrf-bge-small | 68.00 | 48.06 | 43.55 | 38.48 | 21.41 | 28.06 | 894.50 | 916.02 |
| rerank-bge-small | 71.98 | 52.09 | 46.86 | 42.55 | 403.03 | 531.05 | 894.50 | 1299.55 |

The first six timings come from steps 18–22. The last two share a fresh CPU pass, measuring retrieval through fusion and through reranking for each query. Both rankings matched the step 23 replay for every query. The two rows share the same index build. Step 23 measured only reranking on cached candidates in a different run. Timing varies with load, so small differences across runs do not establish speedups. Totals sum build and sequential query times and exclude model loading, document parsing, scoring and answer generation.

## Paired Hit@5 differences in percentage points

Paper-level bootstrap, 10,000 draws, seed 21. Intervals are exploratory, without multiple-comparison correction. Weighted denotes hybrid.

| Contrast | Change | 95% lower | 95% upper |
|---|---:|---:|---:|
| faiss minus bm25 | 0.94 | -3.07 | 4.98 |
| hybrid minus faiss | 2.46 | -0.35 | 5.27 |
| rrf minus weighted | 2.23 | 0.00 | 4.38 |
| rrf-bge-small minus rrf | 3.52 | 1.00 | 6.02 |
| rrf-bge-small minus faiss-bge-small | 0.82 | -1.90 | 3.50 |
| rerank-bge-small minus rrf-bge-small | 3.99 | 1.55 | 6.40 |
| rerank-bge-small minus bm25 | 13.13 | 10.06 | 16.20 |

The interval for adding BM25 and RRF to BGE-small includes zero. Keep this fusion as the candidate generator for the reranker experiment. The paired reranking gain is positive across the interval. Retain the pretrained run as the control for future fine-tuning. Production defaults are unchanged.

## Reproduce

With steps 18–23 rankings and pinned weights in place, use PowerShell in rag_llm.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:RAYON_NUM_THREADS='4'
python -m evaluation.time_bge_pipeline
python -m evaluation.compare_pipelines
```

The local output is evaluation/datasets/qasper/runs/pipelines-dev-v1.json. See [archived results](../evaluation/baselines/pipelines-dev-v1.json) for all cutoffs and paired intervals.
