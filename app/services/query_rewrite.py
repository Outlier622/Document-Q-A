"""Conservative local retrieval rewrites. Never use answers as query context."""
import re

METRIC = (r"研发(?:投入|费用|支出)|营业收入|营收|净利润|毛利率|现金流|收入|利润|成本|"
          r"\b(?:revenue|net income|profit|costs|cash flow|r&d spending|accuracy|latency)\b")

YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
METRICS = re.compile(METRIC, re.I)
POLITE = re.compile(
    r"^(?:请问|麻烦(?:你)?(?:帮我)?(?:查一下|看看)|请帮我(?:查一下|看看|查询)|"
    r"(?:please\s+)?(?:could|can|would) you (?:please )?(?:tell me|show me|find out)\s+)"
    r"[\s,，:：]*", re.I)
SHORT = re.compile(r"^(?:那|那么|还有|what about\s+|how about\s+|and\s+|in\s+)?"
                   r"((?:19|20)\d{2}年?|" + METRIC + r")(?:呢|怎么样)?[?？。!！]*$", re.I)
DEPENDENT = re.compile(
    r"^(?:它的|它们的|该公司|这家公司|该指标|上述|其(?:中|在|的)|同比|增幅|"
    r"(?:计算|分析|解释|指出|比较|找出)(?:其|同比|增幅|增长|差异|原因)|"
    r"(?:what|how|why|when|where)\b.{0,24}\b(?:it|its|they|their|this|that)\b|"
    r"(?:calculate|explain|identify)\s+(?:the\s+)?(?:growth|difference|change|increase)\b)", re.I)


def rewrite(query, previous=""):
    text = " ".join(query.split())
    text = POLITE.sub("", text) or text
    if not previous or len(previous) > 700:
        return text
    short = SHORT.fullmatch(text)
    if short:
        value = short.group(1)
        pattern = YEAR if YEAR.search(value) else METRICS
        matches = list(pattern.finditer(previous))
        if len(matches) == 1:
            old = matches[0]
            if pattern is YEAR:
                value = value.removesuffix("年")
            return previous[:old.start()] + value + previous[old.end():]
        if matches:
            return text
    if short or DEPENDENT.search(text):
        combined = previous.rstrip(" ?？。") + " — " + text
        if len(combined) <= 4000:
            return combined
    return text


def document_query(query, history, document_id):
    if not document_id:
        return query
    previous = ""
    for item in (history or [])[-12:]:
        get = item.get if isinstance(item, dict) else lambda k: getattr(item, k, None)
        if get("document_id") != document_id:
            continue
        if get("source_type") in {"web_search", "document_and_web", "general_knowledge"}:
            continue
        if get("query"):
            previous = rewrite(get("query"), previous)
    return rewrite(query, previous)


def rewrite_tasks(tasks):
    # Use sibling context only for dependent clauses, never stored chat history.
    rewritten = []
    for task in tasks:
        rewritten.append(rewrite(task, rewritten[-1] if rewritten else ""))
    return rewritten
