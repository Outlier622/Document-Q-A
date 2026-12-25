# Step 33 — Reranker hyperparameter search

The best observed dev nDCG@5 was 45.11% with a learning rate of 2e-6, batch size 32 and one epoch. This run retrieved evidence in 630 of 853 queries at rank five or better. The pretrained reference hit 614. A higher learning rate of 2e-5 with batch size 16 gave 642 hits but ranked the first relevant result lower on average.

## Results

Ranking metrics are percentages. Dev loss uses binary cross entropy with logits.

| LR | Batch | Epoch | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | Dev loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | — | 0 | 71.98 | 52.09 | 46.86 | 42.55 | 1.0231 |
| 2e-6 | 16 | 1 | 73.62 | 53.26 | 48.96 | 43.88 | 0.5036 |
| 5e-6 | 16 | 1 | 73.15 | 53.90 | 42.76 | 40.80 | 0.5174 |
| 1e-5 | 16 | 1 | 73.97 | 54.52 | 41.59 | 40.15 | 0.6908 |
| 2e-5 | 16 | 1 | 75.26 | 55.70 | 42.55 | 41.18 | 0.8110 |
| 2e-6 | 8 | 1 | 73.86 | 53.47 | 48.25 | 43.59 | 0.4776 |
| 2e-6 | 32 | 1 | 73.86 | 54.15 | 50.49 | 45.11 | 0.7046 |
| 2e-6 | 32 | 2 | 73.04 | 52.89 | 47.43 | 42.93 | 0.4954 |
| 2e-6 | 32 | 3 | 73.86 | 54.40 | 45.13 | 42.37 | 0.4899 |

## Method

The staged search fixed batch size 16 for four learning rates, then compared three batch sizes at the selected rate. A fresh three-epoch run kept optimizer state across epochs and reproduced the first epoch's four ranking metrics. Selection maximized nDCG@5, breaking ties by MRR@5, Hit@5 and Recall@5. The 1e-5 reference reused the step 32 export after checking its configuration and hashes. Eight distinct configurations were evaluated, with one seed (32) and no full factorial search.

Training used 11,561 screened QASPER train pairs, full-parameter AdamW, weight decay 0.01 and gradient clipping at 1.0. Dev evaluation used the fixed top ten BGE-small RRF candidates per query, batch size 10. The exported winner reproduced all four metrics on reload. This is a dev selection result. The independent test set remains unused. No service defaults changed.

## Reproduction

With steps 29–32 available and CUDA PyTorch enabled, run `python -m evaluation.tune_reranker`. Completed trials are cached in `evaluation/datasets/qasper/training/sweep-v1`. The selected Hugging Face model and tokenizer are under `best/`. See [full results](../evaluation/baselines/sweep-v1.json) for timings, weight digest and per-epoch metrics.
