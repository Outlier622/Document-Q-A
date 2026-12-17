"""Locally authored arithmetic questions on held-out QASPER papers."""
import argparse
from hashlib import sha256
import json
import re

from evaluation import abstention, sample_qasper as base
from evaluation.records import Document, Evidence, Question, Reference

VERSION = "qasper-reasoning-v1"
LOCK = base.LOCK.with_name(VERSION + ".json")

# Each operand is tied to a source location and a verbatim supporting phrase.
CASES = [
    ("1909.05190", "How many more pairs are in the labeled hard similarity dataset than in the transitive sentence similarity dataset?",
     ("s8:p1", "230 event pairs"), ("s9:p0", "108 pairs of transitive sentences"), "-", 122),
    ("1911.09247", "How many MQR instances are there in TRAIN and TEST combined, excluding DEV?",
     ("s5:p9", "423,495 instances"), ("s5:p8", "2,113 instances in TEST"), "+", 425608),
    ("1712.00733", "How many images in the full Visual7W dataset were not used to generate the reported open-domain question-answer pairs from the test split?",
     ("s8:p1", "47,300 images"), ("s12:p3", "8,425 images"), "-", 38875),
    ("1909.03553", "What is the ratio of manually extracted qualitative relation sentences to questions sampled for the QuaRTz human baseline? Give the quotient as an integer.",
     ("s3:p0", "400 sentences"), ("s3:p17", "100 questions"), "/", 4),
    ("1911.04873", "How many more examples does one full polynomial dataset contain than the joint set of all AIM rewrite rules?",
     ("s3:p2", "300 000 examples"), ("s5:p1", "41396 examples"), "-", 258604),
    ("2003.12139", "What is the numerical difference between the raw tweet count collected via Twitter search before filtering and the MTurk tweet count used for classifier training and testing combined?",
     ("s6:p0", "2,803,164 tweets"), ("s4:p0", "3,000 tweets"), "-", 2800164),
]


def numbers(text):
    return {int(re.sub(r"[, ]", "", n)) for n in
            re.findall(r"\d{1,3}(?:[, ]\d{3})+|\d+", text)}


def make_case(doc, spec):
    paper, prompt, left, right, op, expected = spec
    paragraphs = {p.passage_id: p.text for p in doc.passages if p.kind == "paragraph"}
    evidence, values = [], []
    if left[0] == right[0] or doc.document_id != f"qasper:{paper}":
        raise ValueError("Need two different passages from the specified paper")
    for suffix, phrase in (left, right):
        pid = f"{doc.document_id}:{suffix}"
        text = paragraphs[pid]
        if phrase not in text:
            raise ValueError(f"Missing source phrase at {pid}")
        value, = numbers(phrase)
        values.append(value)
        evidence.append(Evidence(text=text, candidate_ids=[pid]))
    if any(set(values) <= numbers(p.text) for p in doc.passages):
        raise ValueError(f"Both values occur in one passage: {paper}")
    a, b = values
    if op not in ("+", "-", "/") or (
        (a + b if op == "+" else a - b if op == "-" else a / b) != expected
    ):
        raise ValueError("Incorrect calculation")
    uid = f"{VERSION}:{paper}"
    ref = Reference(annotation_id=uid + ":local", kind="abstractive",
                    value=str(expected), evidence=evidence, highlights=[left[1], right[1]])
    q = Question(document_id=doc.document_id, question_id=uid,
                 question=prompt + " Return only the integer.", references=[ref])
    q.check_document(doc)
    return q


def generate():
    previous, files = abstention.generate()
    base.save(previous, files, abstention.LOCK, False)
    used = {json.loads(line)["document_id"] for version in (base.VERSION, abstention.VERSION)
            for line in (base.ROOT / version / "inputs.jsonl").read_bytes().splitlines()}
    docs = {d.document_id: d for d in base.read("documents", Document)}
    questions = []
    for spec in CASES:
        key = "qasper:" + spec[0]
        if key in used:
            raise ValueError(f"Reused paper: {key}")
        questions.append(make_case(docs[key], spec))
        used.add(key)
    data = base.serialize(docs, questions)
    lock = dict(version=VERSION, source="local questions on QASPER v0.3 test papers",
                size=len(questions), total=len(used),
                question_ids=[q.question_id for q in questions],
                sha256={k: sha256(v).hexdigest() for k, v in data.items()})
    return lock, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true")
    args = parser.parse_args()
    lock, data = generate()
    base.save(lock, data, LOCK, args.init)
    print(lock["size"], "new cases,", lock["total"], "distinct documents")
