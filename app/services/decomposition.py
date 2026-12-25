"""Bounded local query planning and evidence fusion for the PDF library."""
from collections import Counter
from itertools import zip_longest
import re

from app.services.library_search import search_library
from app.services.query_rewrite import METRIC, rewrite_tasks

LIMIT = 4
CLAUSES = re.compile(
    r"[;；\n。]+|[?？]+\s*(?=\S)|[,，]?\s*(?:并且|并|然后|再)(?=计算|分析|解释|比较|指出|列出|说明|找出)"
    r"|,?\s+(?:and\s+then|and|then)\s+(?=what|how|why|which|compare|explain|identify|calculate|list|summarize)",
    re.I)
YEARS = re.compile(r"(?<!\d)((?:19|20)\d{2})(?:年)?\s*(?:与|和|及|、|and|vs\.?|versus)\s*((?:19|20)\d{2})(?!\d)", re.I)
PAIR = re.compile(fr"({METRIC})\s*(?:和|及|与|、|and|vs\.?)\s*({METRIC})", re.I)


def decompose(query):
    parts = [p.strip(" ,，") for p in CLAUSES.split(query) if p.strip(" ,，")]
    tasks = []
    for part in parts:
        variants = [part]
        for pattern in (YEARS, PAIR):
            expanded = []
            for text in variants:
                match = pattern.search(text)
                if match:
                    expanded.extend(text[:match.start()] + value + text[match.end():]
                                    for value in match.groups())
                else:
                    expanded.append(text)
            variants = expanded
        tasks.extend(variants)
    unique = {t.casefold(): t for t in tasks}
    if len(unique) < 2:
        return [query]
    if len(unique) > LIMIT:
        return list(unique.values())[:LIMIT-1] + [query]
    return list(unique.values())


def retrieve_plan(request, tasks):
    queries = rewrite_tasks(tasks)
    pools = [search_library(request.model_copy(update={"query": task})) for task in queries]
    if len(tasks) == 1:
        result = pools[0]
        for hit in result["document_sources"]:
            hit["subquestions"] = [1]
    else:
        # Avoid comparing logits across different queries. Give each document
        # a turn and alternate tasks within it, collapsing repeated chunks.
        queues = []
        for offset, uid in enumerate(request.document_ids):
            groups = [[(i, h) for h in pool["document_sources"] if h["document_id"] == uid]
                      for i, pool in enumerate(pools, 1)]
            start = offset % len(groups)
            queues.append([h for batch in zip_longest(*(groups[start:] + groups[:start]))
                           for h in batch if h])
        merged = {}
        counts = Counter()
        for batch in zip_longest(*queues):
            for entry in batch:
                if not entry:
                    continue
                i, hit = entry
                meta = hit["metadata"]
                key = (hit["document_id"], meta.get("chunk_id") or (meta.get("page"), hit["text"]))
                if key not in merged:
                    counts[hit["label"]] += 1
                    merged[key] = dict(hit, citation=f"{hit['label']}E{counts[hit['label']]}",
                                       subquestions=[])
                if i not in merged[key]["subquestions"]:
                    merged[key]["subquestions"].append(i)
        result = dict(ranking="interleaved", document_sources=list(merged.values())[:request.top_k])
    result["plan"] = [dict(id=i, query=task, retrieval_query=queries[i-1], candidates=len(pool["document_sources"]),
                           decisions=pool.get("decisions", {}),
                           excerpts=[h["citation"] for h in result["document_sources"]
                                     if i in h["subquestions"]])
                      for i, (task, pool) in enumerate(zip(tasks, pools), 1)]
    return result
