"""Local evidence gate for answers expected to be grounded in retrieved PDFs."""
import re

from app.services.answer_verification import NEGATION, SPLIT, clean, quantities, verify_answer
from app.services.query_rewrite import YEAR
from app.services.evidence_locations import location, sentences


def refusal(query):
    if re.search(r"[\u4e00-\u9fff]", query):
        return "文档证据不足，无法可靠回答。请补充相关资料或明确问题。"
    return "Insufficient document evidence to answer reliably. Please provide relevant material or clarify the question."


def terms(text):
    words = set(re.findall(r"[a-z]{3,}", text)) - {
        "the", "and", "for", "was", "are", "were", "this", "that", "has", "had", "with",
        "document", "from", "million", "billion", "reported", "its", "did", "not",
    }
    for block in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(block[i:i+2] for i in range(len(block)-1))
    return words


def related(claim, sources):
    """Conservative lexical fallback for paraphrases, not semantic entailment."""
    text = clean(claim)
    tokens = terms(text)
    if not tokens:
        return False
    for source in sources:
        raw = source.get("text", "")
        for start, end in sentences(raw, SPLIT):
            sentence = clean(raw[start:end])
            if (bool(NEGATION.search(text)) == bool(NEGATION.search(sentence))
                    and quantities(text) <= quantities(sentence)
                    and len(tokens & terms(sentence)) / len(tokens) >= 0.67):
                return location(source, start, end, "paraphrase")
    return None


def reasons(query, sources, checks, *, require_year=True):
    if not checks or not any(s.get("text", "").strip() for s in sources):
        return ["no_evidence"]
    blocked = set()
    if require_year:
        years = set(YEAR.findall(query))
        for source in sources:
            years.difference_update(YEAR.findall(source.get("text", "")))
        if years:
            blocked.add("missing_year")
    if all(s.get("metadata", {}).get("relevance_logit", 1) <= 0 for s in sources):
        blocked.add("low_score")
    for check in checks:
        for issue in check["issues"]:
            if issue == "wording_needs_review":
                match = related(check["claim"], sources)
                if match:
                    check["matches"] = [match]
                    continue
            blocked.add(issue)
    return sorted(blocked)


def redact(report, issues, sections=None):
    """Never echo a blocked model draft or its unsupported numbers."""
    return {**report, "abstained": True, "status": "insufficient_evidence",
            "reasons": sorted(set(issues)),
            "claims": [c for c in report["claims"] if sections and c["section"] in sections]}


def gate(query, answer, sources):
    report = verify_answer(answer, sources)
    issues = reasons(query, sources, report["claims"])
    if clean(answer) in {"information not found in the document", "not found", "无法回答"}:
        issues.append("model_abstained")
    if issues:
        return refusal(query), redact(report, issues)
    return answer, dict(report, abstained=False, reasons=[])


def library_gate(request, evidence, analysis, report, missing):
    sources = {s["citation"]: s for s in evidence["document_sources"]}
    good, issues = set(), set()
    if missing:
        issues.add("missing_documents")
    # When comparing different years, each PDF may cover just one period.
    single_period = len(set(YEAR.findall(request.query))) == 1
    for finding in analysis.findings:
        if not finding.citations:
            continue
        checks = [c for c in report["claims"] if c["section"] == finding.document]
        refs = [sources[k] for k in finding.citations]
        problems = reasons(request.query, refs, checks, require_year=single_period)
        if problems:
            issues.update(problems)
        else:
            good.add(finding.document)
    if not missing:
        checks = [c for c in report["claims"] if c["section"] == "conclusion"]
        refs = [sources[k] for k in analysis.citations]
        issues.update(reasons(request.query, refs, checks))
    if any(not task["excerpts"] for task in evidence.get("plan", [])):
        issues.add("uncovered_task")
    if issues:
        return good, redact(report, issues, good)
    return good, dict(report, abstained=False, reasons=[])
