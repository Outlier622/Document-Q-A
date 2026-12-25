"""Local post-generation checks against the exact PDF excerpts supplied to the model."""
import re
from decimal import Decimal, localcontext
from unicodedata import normalize

from app.services.evidence_locations import distinct, location, sentences

SPLIT = re.compile(r"[\n。！？；;]+|(?<=[.!?])\s+")
NUMBER = re.compile(
    r"(?<![a-z0-9])(?:[$€£¥]\s*)?[+\-−]?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*(?:%|万亿|亿元|万元|亿|万|千|元|million\b|billion\b|thousand\b|percent\b|usd\b|eur\b|kg\b|km\b))?",
    re.I)
CITATION = re.compile(r"\[(D\d+E\d+)\]")
NEGATION = re.compile(r"\b(?:not|never|no|without|didn't|wasn't|isn't)\b|不|未|没有|无", re.I)


def clean(text):
    return " ".join(normalize("NFKC", text).casefold().split()).strip(" .。!！?？")


def quantities(text):
    return {re.sub(r"[\s,]", "", m.group()).replace("−", "-") for m in NUMBER.finditer(text)}


AMOUNT = r"(\d{1,16}(?:\.\d{1,8})?)\s*(million|billion|thousand|万元|亿元|元|万|亿|usd|eur)?"
EQUATION = re.compile(AMOUNT + r"\s*([+\-−])\s*" + AMOUNT + r"\s*=\s*" + AMOUNT)


def check_equation(match, sources):
    a, ua, op, b, ub, result, unit = match.groups()
    issues, matches = [], []
    if not ua == ub == unit:
        issues.append("unit_mismatch")
    for position, (value, suffix) in enumerate(((a, ua), (b, ub)), 1):
        operand = value + (suffix or "")
        found = []
        for source in sources:
            raw = source.get("text", "")
            for start, end in sentences(raw, SPLIT):
                if operand in quantities(clean(raw[start:end])):
                    found.append(dict(location(source, start, end, "operand"),
                                      operand=operand, operand_index=position))
        if not found:
            issues.append("operand_not_found")
        else:
            matches.extend(distinct(found))
    with localcontext() as ctx:
        ctx.prec = 40
        actual = Decimal(a) + Decimal(b) if op == "+" else Decimal(a) - Decimal(b)
        if actual != Decimal(result):
            issues.append("arithmetic_mismatch")
    return dict(issues=sorted(set(issues)), matches=matches, computed=str(actual))


def check_claim(claim, sources):
    inline = CITATION.findall(claim)
    if inline:
        sources = [s for s in sources if s.get("citation") in inline]
    text = clean(CITATION.sub("", claim))
    if not inline and (equation := EQUATION.fullmatch(text)):
        return dict(claim=claim, unmatched_values=[], **check_equation(equation, sources))
    values = quantities(text)
    candidates = []
    for source in sources:
        raw = source.get("text", "")
        for start, end in sentences(raw, SPLIT):
            line = clean(raw[start:end])
            if line:
                candidates.append((line, source, start, end))
    issues = []
    if set(inline) - {s.get("citation") for s in sources}:
        issues.append("unknown_citation")
    if not candidates or not text:
        issues.append("no_evidence")
    matches = []
    for line, source, start, end in candidates:
        if text and re.search(r"(?<![a-z0-9])" + re.escape(text) + r"(?![a-z0-9])", line):
            if values <= quantities(line) and bool(NEGATION.search(line)) == bool(NEGATION.search(text)):
                matches.append(location(source, start, end, "literal"))
    missing = sorted(values.difference(*(quantities(line) for line, *_ in candidates)))
    if missing:
        issues.append("number_or_unit_not_found")
    elif values and not any(values <= quantities(line) for line, *_ in candidates):
        issues.append("numbers_not_together")
    if not matches and not issues:
        issues.append("wording_needs_review")
    return dict(claim=claim, issues=issues, unmatched_values=missing,
                matches=distinct(matches))


def verify_groups(groups):
    claims = []
    for section, answer, sources in groups:
        for claim in SPLIT.split(answer):
            if claim.strip():
                claims.append(dict(section=section, **check_claim(claim.strip(), sources)))
    flagged = sum(bool(c["issues"]) for c in claims)
    status = "calculation_checked" if any("computed" in c for c in claims) else "text_match"
    return dict(scope="pdf_excerpts", status="needs_review" if flagged or not claims else status,
                checked=len(claims), flagged=flagged, claims=claims)


def verify_answer(answer, sources):
    return verify_groups([("answer", answer, sources)])


def verify_analysis(analysis, sources, missing):
    groups = [(f.document, f.finding, [sources[c] for c in f.citations])
              for f in analysis.findings if f.citations]
    if not missing:
        groups.append(("conclusion", analysis.conclusion, [sources[c] for c in analysis.citations]))
    report = verify_groups(groups)
    if missing:
        report["status"] = "needs_review"
    return report


def excerpts_from_docs(docs):
    return [dict(excerpt_id=i, text=doc.page_content, metadata=doc.metadata)
            for i, doc in enumerate(docs, 1)]
