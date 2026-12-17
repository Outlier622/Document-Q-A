"""Local lexical metrics. Evidence coverage measures retrieval, not entailment."""
import re
from collections import Counter

from evaluation.metrics import mean, percentile
from evaluation.sample_qasper import category


def tokens(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
    return re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?|\w+", text)


def overlap(actual, expected):
    n = sum((Counter(actual) & Counter(expected)).values())
    return 2 * n / (len(actual) + len(expected)) if n else 0.0


def score(q, answer, retrieved):
    kind = category(q)
    refused = bool(re.search(
        r"information not found|no document or conversation evidence|"
        r"(?:cannot|can't|unable to) (?:answer|determine|find)|"
        r"(?:does not|doesn't) (?:provide|specify|mention|contain|state|report)|"
        r"not (?:specified|provided|mentioned|stated|found|reported)|"
        r"insufficient (?:information|evidence)|^unanswerable\b", answer, re.I))
    actual = tokens(answer)
    em, f1, coverage, supported = [], [], [], []
    for ref in q.references:
        if ref.kind == "unanswerable":
            em.append(int(refused))
            f1.append(int(refused))
            continue
        value = ref.value
        if isinstance(value, bool):
            value = "yes" if value else "no"
        target = tokens(" ".join(value) if isinstance(value, list) else value)
        em.append(int(not refused and actual == target))
        f1.append(0 if refused else overlap(actual, target))
        if ref.evidence and all(e.candidate_ids for e in ref.evidence):
            coverage.append(mean(int(bool(set(e.candidate_ids) & retrieved)) for e in ref.evidence))
            supported.append(f1[-1] if coverage[-1] == 1 else 0.0)
    disputed = kind == "disputed"
    return dict(category=kind, refused=refused,
                exact_match=None if disputed else max(em),
                answer_f1=None if disputed else max(f1),
                evidence_recall=None if disputed else max(coverage, default=None),
                grounded_f1=None if disputed else max(supported, default=None),
                refusal_recall=int(refused) if kind == "unanswerable" else None,
                false_refusal=int(refused) if kind not in ("disputed", "unanswerable") else None)


def summarize(rows):
    good = [r for r in rows if not r.get("error")]
    report = dict(attempted=len(rows), succeeded=len(good), failed=len(rows)-len(good))
    for metric in ("answer_f1", "exact_match", "evidence_recall", "grounded_f1", "refusal_recall",
                   "false_refusal", "latency_ms", "index_ms", "input_tokens", "output_tokens"):
        values = [r[metric] for r in good if r.get(metric) is not None]
        report[metric] = dict(mean=mean(values), n=len(values))
    for p in (50, 95):
        report[f"p{p}_ms"] = percentile([r["latency_ms"] for r in good], p)
    costs = [r.get("estimated_usd") for r in rows]
    classified = [r for r in good if r.get("category") not in (None, "disputed")]
    tp = sum(r["refused"] and r["category"] == "unanswerable" for r in classified)
    refusals = sum(r["refused"] for r in classified)
    positives = sum(r["category"] == "unanswerable" for r in classified)
    report["refusal_precision"] = tp / refusals if refusals else None
    report["refusal_f1"] = 2 * tp / (positives + refusals) if positives else None
    report["estimated_usd"] = sum(costs) if costs and None not in costs else None
    return report
