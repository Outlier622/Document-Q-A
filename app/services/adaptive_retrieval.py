"""One bounded local retry per query and document. Logits are not probabilities."""
import re

from app.services.query_rewrite import YEAR


def assess(query, ranked):
    years = set(YEAR.findall(query))
    for doc, score in ranked:
        if score > 0:
            years.difference_update(YEAR.findall(doc.page_content))
    reasons = []
    if not ranked or ranked[0][1] <= 0:
        reasons.append("low_score")
    if years:
        reasons.append("missing_year")
    return reasons, sorted(years)


def broaden(query, missing):
    # Use a different search string for discovery only. Preserve negation,
    # names and units. The scorer always sees the original question.
    text = re.sub(r"^(?:what (?:was|is|were|are)|how much (?:did|does)|"
                  r"could you tell me|please list)\s+|^(?:请问|请列出|请比较|请说明)",
                  "", query.strip(), flags=re.I).strip(" ?？")
    if missing:
        # Keep year ranges, dates and non-English suffixes intact.
        suffix = re.search(r"\s+(?:in|for)\s+((?:19|20)\d{2})$", text, re.I)
        if suffix and suffix.group(1) in missing:
            text = suffix.group(1) + " " + text[:suffix.start()]
        elif text == query.strip():
            text = " ".join(missing) + " " + text
    text = " ".join(text.split())
    return text if text and len(text) <= 4000 else query


def adaptive_search(index, scorer, query, k, rerank):
    depth = max(10, k)
    hits = index.similarity_search_with_score(query, k=depth)
    ranked = rerank(query, hits, scorer, k)
    reasons, missing = assess(query, ranked)
    trace = dict(rounds=1, initial_candidates=len(hits), reasons=reasons,
                 missing_years=missing, new_candidates=0, remaining=reasons)
    if reasons and len(hits) < len(index.by_id):
        retry_query = broaden(query, missing)
        extra = index.similarity_search_with_score(retry_query, k=depth * 2)
        seen = {doc.metadata["chunk_id"] for doc, _ in hits}
        fresh = []
        for doc, score in extra:
            key = doc.metadata["chunk_id"]
            if key not in seen:
                fresh.append((doc, score))
                seen.add(key)
        if fresh:
            # Top k of the union only needs the top k of each disjoint set.
            ranked.extend(rerank(query, fresh, scorer, k))
            ranked.sort(key=lambda pair: -pair[1])
            ranked = ranked[:k]
        remaining, _ = assess(query, ranked)
        trace.update(rounds=2, retry_query=retry_query, new_candidates=len(fresh),
                     remaining=remaining)
    return ranked, trace
