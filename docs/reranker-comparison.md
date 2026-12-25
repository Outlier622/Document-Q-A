# Step 36 — Pretrained vs fine-tuned Cross-Encoder

On QASPER dev, the step 34 export ranked relevant chunks earlier than the step 31 pretrained model. The strongest evidence concerns ranking quality. The Top-5 hit rate increased by 16 questions, with considerable uncertainty. Retain the fine-tuned model as a candidate for the independent test.

## Paired results

Both versions scored the same 853 eligible questions from 277 papers, using the original ten BM25 + BGE-small RRF candidates for each. These are retrieval metrics. No answers were generated. V1 and V4 refer to the local DocumentQA-CrossEncoder registry.

| Metric | V1 % | V4 % | Change (pp) | 95% interval (pp) | Holm p |
|---|---:|---:|---:|---:|---:|
| hit@5 | 71.98 | 73.86 | +1.88 | 0.00 to 3.82 | 0.0743 |
| recall@5 | 52.09 | 54.15 | +2.06 | 0.68 to 3.44 | 0.0062 |
| mrr@5 | 46.86 | 50.49 | +3.63 | 1.94 to 5.34 | 0.0004 |
| ndcg@5 | 42.55 | 45.11 | +2.56 | 1.40 to 3.76 | 0.0004 |

The first result hit evidence for 276 vs 312 questions. Both models hit the top five on 587 questions. V4 gained 43 and lost 27. Both missed 196, including 141 with no relevant chunk in the top ten. The common Hit@10 ceiling was 83.47%. Gold evidence passage coverage at five increased from 56.58% to 58.56%.

We resampled papers with replacement 10,000 times, retaining all their questions and computing query-weighted paired differences. Intervals are pointwise percentile estimates. Two-sided sign-flip tests swapped model labels within each paper as a unit (10,000 draws, seed 36). Holm adjustment covers the four reported tests. This dev set influenced hyperparameter selection and early stopping. Treat the inference as exploratory, with no adjustment for model selection or training-seed variability.

## Question groups

| Group | Questions | Hit@5 V1 % | Hit@5 V4 % | nDCG@5 V1 % | nDCG@5 V4 % |
|---|---:|---:|---:|---:|---:|
| extractive | 439 | 74.03 | 75.17 | 46.04 | 47.42 |
| single_evidence | 395 | 68.10 | 69.37 | 47.90 | 49.17 |
| multiple_evidence | 458 | 75.33 | 77.73 | 37.94 | 41.60 |
| mixed | 186 | 75.27 | 77.96 | 42.45 | 46.84 |
| yes_no | 82 | 62.20 | 59.76 | 35.47 | 35.88 |
| abstractive | 146 | 67.12 | 72.60 | 36.16 | 41.12 |

Mixed indicates references with different answer formats. Single and multiple evidence form a separate partition based on the union of unique evidence IDs. Multiple evidence does not establish that multi-hop reasoning is required. Subgroup comparisons are descriptive. The yes/no subset lost two top-five hits and merits inspection.

## GPU cost per question

| Model | Mean ms | Median ms | P95 ms | Parameter MiB | Peak additional MiB |
|---|---:|---:|---:|---:|---:|
| V1 | 17.76 | 17.47 | 21.78 | 86.65 | 78.43 |
| V4 | 17.78 | 17.49 | 21.87 | 86.65 | 78.43 |

RTX 3060 Laptop GPU, FP32, one batch of ten pairs per query, five warm-up calls per model. Two timed calls per model per question, reversing the order on the second pass (1,706 calls per model). Timings include tokenization, transfers, synchronized inference and sorting. Initial retrieval, model loading and generation are excluded. The memory column measures peak PyTorch allocation above the resident baseline with both models already loaded. It excludes driver overhead and reserved memory. Small timing differences should not be interpreted as a speedup.

## Reproduction

Use the CUDA overlay from step 32 and the local tracking environment from step 35. The GPU stage checks model and candidate hashes. The comparison stage checks all four earlier metrics against the archived baselines. Omit --mlflow to skip logging.

```powershell
$env:PYTHONPATH=(Resolve-Path .tools/torch-cu118).Path; $env:HF_HUB_OFFLINE='1'; $env:OMP_NUM_THREADS='4'; $env:RAYON_NUM_THREADS='4'; & "$HOME\miniconda3\envs\rag_llm\python.exe" -B -m evaluation.benchmark_rerankers
& ".\.tools\mlflow-runtime\Scripts\python.exe" -B -m evaluation.compare_rerankers --mlflow
```

See [archived summary](../evaluation/baselines/paired-rerank-v1.json). Per-query scores, ranks and timings stay in the ignored evaluation/datasets/qasper/runs/paired-rerank-v1 directory. Neither the production model nor the independent test set was changed.
