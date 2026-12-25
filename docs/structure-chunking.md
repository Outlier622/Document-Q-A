# 第 16 步 · 章节和语义分块

运行环境为 rag_llm。使用 QASPER dev 的 281 篇论文，1,005 道问题。沿用第一阶段的规范化文本，校验第 15 步固定窗口哈希。分块后才读取标注。12 条非唯一定位记录排除，重复标注按出现次数计数。

| 方法 | 片段数 | 平均字符数 | 完整证据 / 2,796 | 完整率 |
|---|---:|---:|---:|---:|
| 固定窗口 | 8,883 | 987.47 | 1,739 | 62.20% |
| 递归 | 8,884 | 982.94 | 1,745 | 62.41% |
| 章节结构 | 12,561 | 560.39 | 2,499 | 89.38% |
| 章节结构 + 相邻段落语义 | 13,891 | 506.64 | 2,499 | 89.38% |

## 规则和边界

- 四种方法上限均为 1,000 个 Unicode 码点。固定和递归以 200 为重叠参数。为保持第一阶段输入一致，QASPER 各段以空格连接，递归法主要按空格断开。
- 结构方案无重叠。同一章节内按顺序装入完整段落，超长段落优先在窗口后半段的句末切分，其次按空格，最后硬切。QASPER 用章节 ID 区分同名章节。标题、摘要和各图注各自成组，可能产生短片段。
- 语义方案在结构约束上使用本地 all-MiniLM-L6-v2。对能同时装入一个窗口的同章相邻段落计算归一化向量点积，低于 0.35 时另起一块，标题与后文间不做语义切分。阈值是初始选择，未寻优。超长段内部不做句向量聚类，模型自身的输入截断仍适用。
- 两种方案都保住了不超过上限的全部 2,499 条证据。另 297 条超过上限。完整率已到该指标在此长度下的上限，无法用于判断两种方案的检索优劣。固定与结构方案的重叠也不同，不能把差值归因于单一因素。后续应比较相同预算下的检索命中率、索引体积和延迟。
- PDF 模式不跨页，根据第 14 步提取的章节和段落切分，保留片段偏移及来源。识别误差会传递至边界。上传默认仍使用递归分块。

## 复现

~~~powershell
conda activate rag_llm
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='4'
python -B -m evaluation.compare_chunking
~~~

需要本地模型缓存和规范化的 dev 数据。本次缓存快照为 1110a243fdf4706b3f48f1d95db1a4f5529b4d41。对照 [结果 JSON](../evaluation/baselines/structure-dev-v1.json)。

~~~python
from app.processing.generate_text_chunks import generate_text_chunks_from_pdf
from app.processing.structure_chunking import StructureSplitter, local_minilm

structure = StructureSplitter(size=1000)
semantic = StructureSplitter(size=1000, encoder=local_minilm(), threshold=0.35)
chunks = generate_text_chunks_from_pdf("paper.pdf", "paper.txt", structure=semantic)
~~~

批处理时复用同一个编码器。只用结构时无需初始化 MiniLM，传入 structure=structure 即可。

## PDF 边界检查

7 份去重 PDF 的 893 个有文字页面全部通过位置回查。结构分块 3,820 块，语义分块 14,896 块。903 页文档分别产生 3,501 和 14,054 块。PDF 的短文本块可能被视为独立段落，默认语义阈值在此样本上造成明显碎片化。位置校验未验证语义质量，暂不推荐直接上线。
