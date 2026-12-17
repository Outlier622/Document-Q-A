"""Build a separate document-disjoint supplement for abstention evaluation."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json

from evaluation import sample_qasper as base
from evaluation.records import Document, Question

VERSION = "qasper-abstention-v1"
LOCK = base.LOCK.with_name(VERSION + ".json")


def eligible(q):
    return (len({r.annotation_id for r in q.references}) >= 2
            and all(r.kind == "unanswerable" and r.value is None
                    and not r.evidence and not r.highlights for r in q.references))


def supplement(questions, used_docs):
    groups = defaultdict(list)
    for q in questions:
        if q.document_id not in used_docs and eligible(q):
            groups[q.document_id].append(q)

    def priority(q):
        return (-len({r.annotation_id for r in q.references}), q.question_id)

    return [min(groups[key], key=priority) for key in sorted(groups)]


def generate():
    original, files = base.generate()
    base.save(original, files, base.LOCK, False)
    ids = set(original["question_ids"])
    questions = list(base.read("questions", Question))
    existing = [q for q in questions if q.question_id in ids]
    prior = [q for q in existing if eligible(q)]
    if len(prior) != original["categories"]["unanswerable"]:
        raise ValueError("Base unanswerable annotations need review")
    extra = supplement(questions, {q.document_id for q in existing})
    if not extra or len(existing) + len(extra) > 300:
        raise ValueError("Unexpected supplement size")
    docs = {d.document_id: d for d in base.read("documents", Document)}
    data = base.serialize(docs, extra)
    lock = dict(version=VERSION, split="test", base_version=base.VERSION,
                base_gold_sha256=original["sha256"]["gold"],
                size=len(extra), total=len(existing) + len(extra),
                base_unanswerable_ids=sorted(q.question_id for q in prior),
                question_ids=[q.question_id for q in extra],
                sha256={k: sha256(v).hexdigest() for k, v in data.items()})
    return lock, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Freeze once")
    args = parser.parse_args()
    lock, data = generate()
    base.save(lock, data, LOCK, args.init)
    print("New:", lock["size"], "Existing:", len(lock["base_unanswerable_ids"]),
          "Combined benchmark:", lock["total"])
