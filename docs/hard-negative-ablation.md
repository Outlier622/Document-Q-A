# Step 37 — Hard-negative ablation on QASPER dev

Replacing half of the random negatives with mined negatives increased mean nDCG@5 by 0.32 percentage points. All three paired seeds favored the mixed arm on all four metrics. None of the four differences reached the 5% significance threshold. These data support keeping the mixed arm as a candidate, with uncertainty about the size and reproducibility of the gain.

## Controlled comparison

The step 29 screen yielded 2,158 queries from 838 train papers with all three sample types. Within each query, the smallest pool determined the number of matched positive, random and hard slots. Sampling was without replacement. Seed 37 fixed the sample draw and the 1,776 negative positions replaced across the full dataset. Each substitution used a hard passage for the same question. Individual questions need not have a 50/50 negative mix.

| Arm | Positive | Random | Hard | Total |
|---|---:|---:|---:|---:|
| B — random | 3,552 | 3,552 | 0 | 7,104 |
| C — mixed | 3,552 | 1,776 | 1,776 | 7,104 |

Each paired run used the same pretrained MiniLM-L-6 weights, example order, positive passages and labels. Training used one epoch, 222 AdamW updates, learning rate 2e-6, batch size 32, weight decay 0.01 and gradient clipping at 1.0. Each exported model was reloaded and scored on the same 853 dev queries from 277 papers with ten RRF candidates per question. The pretrained reference comes from step 36. Step 34 used 11,561 pairs with a different class ratio and cannot isolate the effect of mining.

## Results

Rates are percentages. Differences use unrounded values in percentage points. The direct comparison is C minus B. All figures measure retrieval.

| Metric | Pretrained | B mean | C mean | Change | 95% interval | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hit@5 | 71.98 | 74.25 | 74.76 | +0.51 | 0.00 to 1.08 | .0972 | .2368 |
| Recall@5 | 52.09 | 53.93 | 54.21 | +0.29 | −0.02 to 0.64 | .0942 | .2368 |
| MRR@5 | 46.86 | 50.86 | 51.36 | +0.49 | −0.02 to 1.01 | .0603 | .2368 |
| nDCG@5 | 42.55 | 45.42 | 45.74 | +0.32 | −0.01 to 0.66 | .0592 | .2368 |

| Training seed | B nDCG@5 | C nDCG@5 | Change |
|---|---:|---:|---:|
| 32 | 45.37 | 45.78 | +0.40 |
| 33 | 45.52 | 45.68 | +0.16 |
| 34 | 45.35 | 45.76 | +0.40 |

Averaging the three scores for each query before resampling avoids counting repeat runs as additional questions. The intervals are pointwise paper-cluster bootstrap percentiles. Two-sided paired sign flips swap model assignments by paper. Both procedures use 10,000 draws with seed 36. Holm adjusts the four tests. These estimates condition on the chosen training samples and seeds. The dev set influenced earlier model selection. The independent test set remains untouched.

## Reproduction

With steps 29–36 available locally, run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH=(Resolve-Path .tools/torch-cu118).Path; $env:HF_HUB_OFFLINE='1'; $env:OMP_NUM_THREADS='4'; $env:RAYON_NUM_THREADS='4'; & "$HOME\miniconda3\envs\rag_llm\python.exe" -B -m evaluation.ablate_negatives
& ".\.tools\mlflow-runtime\Scripts\python.exe" -B -m evaluation.compare_ablation --mlflow
```

Completed runs are cached in `evaluation/datasets/qasper/training/ablation-v1`. This directory contains both sample sets and each run's weights, tokenizer, scores and timing. The [summary](../evaluation/baselines/ablation-v1.json) includes all hashes and per-seed results. MLflow names start with 37-. Mean entries are aggregates and do not represent deployable weights. No model was promoted.
