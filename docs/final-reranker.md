# Step 39 — Frozen QASPER250-v1 evaluation

Mixed-32 was selected on development nDCG@5 before this test. All 250 papers are disjoint by ID from train and dev. Each question searches its own paper. All inputs ran, with 204 scored under the existing unique-evidence protocol. Exclusions were 28 disputed, 13 unanswerable and 5 without uniquely mapped evidence. These results measure ranking only. They do not establish generation accuracy, abstention quality or PDF parsing performance.

Structure chunks use a 1,000-character limit. BM25 and BGE-small FAISS each supply up to ten results to RRF (constant 60). Both cross-encoders reorder the same top ten. Recall counts relevant chunks. A chunk is relevant when it overlaps a uniquely mapped reference passage.

| Method | Hit@1 | Hit@5 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 17.65% | 60.29% | 38.32% | 33.39% | 29.67% |
| BGE | 28.43% | 72.55% | 47.16% | 45.08% | 38.57% |
| RRF | 30.39% | 67.16% | 43.36% | 44.75% | 37.14% |
| RRF + pretrained | 35.78% | 75.49% | 50.62% | 50.23% | 42.96% |
| RRF + Mixed-32 | 40.69% | 75.98% | 51.62% | 54.43% | 45.47% |

RRF alone trails BGE on Hit@5. Both rerankers share a Hit@10 ceiling of 179/204. Mixed-32 improves first-place hits from 73 to 83 and top-five hits from 154 to 155.

Paired by paper, 10,000 bootstrap samples for nominal 95% intervals and 10,000 two-sided sign flips with Holm correction across four tests, seed 36. Mixed-32 minus pretrained in percentage points follows.

| Metric | Difference | 95% interval | Adjusted p |
|---|---:|---:|---:|
| nDCG@5 | +2.51 | [0.58, 4.49] | 0.0369 |
| MRR@5 | +4.20 | [1.43, 7.11] | 0.0140 |
| Recall@5 | +1.01 | [-1.76, 3.83] | 1.0000 |
| Hit@5 | +0.49 | [-2.94, 3.92] | 1.0000 |

The test supports better ordering. Evidence for improved top-five coverage is inconclusive. Keep the checkpoint frozen. Future tuning should use development data.

On RTX 3060 Laptop, mean reranking took 22.65 ms for Mixed-32 and 22.97 ms for pretrained across 250 queries, one warmup per model and alternating order. These timings exclude retrieval and API overhead and do not predict CPU service latency.

Run `python -m evaluation.final_reranker` with CUDA, local pinned models and the frozen dataset, then `python -m evaluation.verify_final`. Use the local MLflow environment for `python -m evaluation.verify_final --track-only`. The [archived report](../evaluation/baselines/final-reranker-v1.json) includes hashes and timing. Per-query outputs stay local in evaluation/datasets/qasper/runs/final-reranker-v1. Timing varies across runs.
