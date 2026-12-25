# 第 21 步 · Reciprocal Rank Fusion

复用 [原评估口径](bm25-baseline.md) 和 [等权融合](hybrid-baseline.md) 的候选范围。每篇论文独立检索，BM25 和 FAISS 各取前 10，按片段 ID 合并。每一路对出现的片段贡献 1/(60 + rank)，排名从 1 开始，缺席贡献 0。同分时按最佳单路名次、片段 ID 排序。60 为预设常数，未调参。第 1 名的单路贡献约 0.01639，两个第 10 名合计约 0.02857，因此当前深度内双路共同返回的片段优先。原始相似度不参与融合。

## 验证集结果

281 篇论文、12,561 个结构分块、1,005 次查询。可计分的 853 题来自 277 篇论文。第 20 步和本轮实测均通过历史单路候选回放核验。

| K | Hit | Recall | MRR | nDCG | 证据覆盖 |
|---|---:|---:|---:|---:|---:|
| 1 | 27.67% | 16.27% | 0.2767 | 0.2767 | 18.15% |
| 3 | 51.93% | 33.70% | 0.3822 | 0.3129 | 37.37% |
| 5 | 64.48% | 45.64% | 0.4110 | 0.3627 | 49.49% |
| 10 | 81.83% | 64.27% | 0.4343 | 0.4358 | 68.40% |

与等权融合相比，前五新增命中 63 题、失去 44 题，746 题命中状态不变。以论文为单位有放回抽样 10,000 次，种子 21，每次对抽到的全部问题取平均配对差。下列 95% 区间为百分位估计，未校正多重比较，不能代替独立测试验证。

| 指标 | RRF 减等权融合 | 95% 区间 |
|---|---:|---:|
| Hit@5 | +2.23 个百分点 | 0.00 至 4.38 |
| Recall@5 | +1.75 个百分点 | −0.03 至 3.54 |
| MRR@5 | +0.0178 | 0.0043 至 0.0316 |
| nDCG@5 | +0.0143 | 0.0026 至 0.0263 |
| 证据覆盖@5 | +2.04 个百分点 | 0.16 至 3.92 |

CPU 上累计索引构建 424.64 秒，含 MiniLM 文档编码。含查询编码、两路检索和融合的 Top 10 平均延迟 13.19 ms，P50 11.00 ms，P95 18.94 ms。与之前结果分次运行，无法把计时差归因于融合方式。未调用生成模型，未测最终回答质量。

## 复现

在 rag_llm 和项目根目录使用本地 MiniLM 与规范化 dev 数据。复核需要第 18 至 20 步保留的逐题排名。应用代码可显式选择 HybridIndex(chunks, encoder, depth=10, rrf_constant=60)，默认仍为等权分数融合。

~~~powershell
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
$env:RAYON_NUM_THREADS='4'
python -B -m evaluation.verify_hybrid --rrf --replay-only
python -B -m evaluation.hybrid_benchmark --rrf
python -B -m evaluation.verify_hybrid --rrf
python -B -m evaluation.rrf_paired
~~~

[实测汇总](../evaluation/baselines/rrf-dev-v1.json) · [逐题配对统计](../evaluation/baselines/rrf-paired-dev-v1.json) · [回放校验](../evaluation/baselines/rrf-verified-dev-v1.json)
