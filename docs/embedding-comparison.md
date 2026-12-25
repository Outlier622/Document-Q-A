# Step 22 — Local embedding comparison

QASPER dev only, single-paper retrieval. The 281 papers yield 12,561 structure-aware chunks (size 1,000, overlap 0). All 1,005 queries were run. Metrics average over 853 eligible queries, excluding 75 disputed, 60 unanswerable and 17 without uniquely mapped evidence. Hit@5 measures whether any evidence was found, not generated answer accuracy.

Reuse the MiniLM and BM25 rankings from steps 19 and 18. Encode unprefixed queries and chunks on CPU, normalize embeddings and search each paper with FAISS IndexFlatIP. Each encoder uses its native token limit (MiniLM 256, BGE 512), so truncation can contribute to differences. The comparison script checks chunk hashes and question labels, recomputes metrics, and checks MiniLM RRF against step 21.

## Reproduction

From the repository root in the rag_llm environment with step 18 and 19 rankings present, run in PowerShell

```powershell
python -m evaluation.fetch_bge
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:RAYON_NUM_THREADS='4'
python -m evaluation.dense_benchmark --model small
python -m evaluation.dense_benchmark --model base
python -m evaluation.compare_embeddings
```

See [machine-readable results](../evaluation/baselines/embeddings-dev-v1.json) for pinned BGE revisions, per-cutoff metrics and paired intervals. Downloads are public, and all inference is local.

## Results

| Encoder | Dense Hit@5 | Recall@5 | MRR@5 | nDCG@5 | RRF Hit@5 | RRF Recall@5 |
|---|---:|---:|---:|---:|---:|---:|
| MiniLM-L6-v2 | .59789 | .42524 | .35952 | .33045 | .64478 | .45639 |
| BGE-small-en-v1.5 | .67175 | .47476 | .41403 | .37371 | .67995 | .48058 |
| BGE-base-en-v1.5 | .64713 | .46524 | .40784 | .37310 | .68347 | .48424 |

RRF combines each dense top 10 with BM25 top 10 at constant 60. The small model gains 7.39 percentage points in dense Hit@5 over MiniLM (95% paired bootstrap interval +3.91 to +10.85 points, 10,000 paper-level resamples, seed 21). Base minus small ranges from −5.37 to +0.35 points, so the dense lead over base is uncertain. RRF differences are descriptive only.

| Encoder | Total build (s) | Mean query (ms) | p95 (ms) | Raw vectors (MiB) |
|---|---:|---:|---:|---:|
| MiniLM | 466.3 | 14.89 | 18.47 | 18.40 |
| BGE-small | 742.1 | 14.84 | 18.00 | 18.40 |
| BGE-base | 2931.2 | 45.60 | 60.69 | 36.80 |

Dense timings include document encoding in build and query encoding in search. Separate CPU runs are subject to noise. Raw float32 storage sums all papers at 384 or 768 dimensions and excludes index overhead and model memory. Papers were indexed separately. Replay does not measure live hybrid latency.

Use small as the next local reranking candidate. Base adds three RRF hits out of 853 at roughly triple the dense query time. Production defaults remain unchanged.
