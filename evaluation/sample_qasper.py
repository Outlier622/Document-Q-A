"""Freeze a document-diverse QASPER benchmark without calling a model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json

from evaluation.qasper import ROOT
from evaluation.records import Document, Question
from evaluation.split_qasper import MANIFEST, build_manifest

VERSION = "qasper250-v1"
LOCK = MANIFEST.with_name(VERSION + ".json")
SIZE = 250


def category(q):
    kinds = {r.kind for r in q.references}
    if len(kinds) == 1:
        return next(iter(kinds))
    return "disputed" if "unanswerable" in kinds else "mixed"


def multi(q, paragraphs):
    return any(len({e.candidate_ids[0] for e in r.evidence
                    if e.status == "unique" and e.candidate_ids[0] in paragraphs}) >= 2
               for r in q.references)


def rank(key):
    return sha256(f"{VERSION}:{key}".encode()).digest()


def select(groups, size):
    """Largest remainders, then match each quota slot to a distinct paper."""
    total = sum(map(len, groups.values()))
    if not 0 < size <= total:
        raise ValueError("Invalid sample size")
    quotas = {k: size * len(v) // total for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(size * len(groups[k]) % total), k))
    for k in order[:size - sum(quotas.values())]:
        quotas[k] += 1
    choices = {k: sorted(v, key=lambda q: rank(q.question_id)) for k, v in groups.items()}
    assigned = {}

    def match(k, visited):
        for q in choices[k]:
            doc = q.document_id
            if doc in visited:
                continue
            visited.add(doc)
            if doc not in assigned or match(assigned[doc][0], visited):
                assigned[doc] = (k, q)
                return True
        return False

    for k in sorted(groups, key=lambda k: (len(groups[k]), k)):
        for _ in range(quotas[k]):
            if not match(k, set()):
                raise ValueError("Cannot meet quotas with distinct documents")
    return sorted(assigned.values(), key=lambda pair: rank(pair[1].question_id))


def read(kind, model):
    with (ROOT / "normalized" / f"test.{kind}.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield model.model_validate_json(line)


def generate():
    if build_manifest() != json.loads(MANIFEST.read_text(encoding="utf8")):
        raise ValueError("Official split lock mismatch")
    docs = {d.document_id: d for d in read("documents", Document)}
    ordered = sorted(docs, key=lambda i: (sum(len(p.text.split()) for p in docs[i].passages), i))
    bands = {i: j * 3 // len(ordered) for j, i in enumerate(ordered)}
    paras = {i: {p.passage_id for p in d.passages if p.kind == "paragraph"}
             for i, d in docs.items()}
    groups = defaultdict(list)
    for q in read("questions", Question):
        i = q.document_id
        groups[category(q), multi(q, paras[i]), bands[i]].append(q)
    sample = select(groups, SIZE)
    data = serialize(docs, [q for _, q in sample])
    lock = dict(version=VERSION, split="test", size=SIZE,
                sha256={k: sha256(v).hexdigest() for k, v in data.items()},
                categories=dict(Counter(k[0] for k, _ in sample)),
                multi_paragraph=sum(k[1] for k, _ in sample),
                length_tertiles=[sum(k[2] == n for k, _ in sample) for n in range(3)],
                question_ids=[q.question_id for _, q in sample])
    return lock, data


def serialize(docs, questions):
    files = {"documents": [], "inputs": [], "gold": []}
    for q in questions:
        files["documents"].append(docs[q.document_id].model_dump_json())
        files["inputs"].append(q.model_dump_json(include={"document_id", "question_id", "question"}))
        files["gold"].append(q.model_dump_json())
    data = {k: ("\n".join(v) + "\n").encode() for k, v in files.items()}
    return data


def save(lock, data, path_lock, init):
    if init:
        with path_lock.open("x", encoding="utf8") as f:
            json.dump(lock, f, indent=2)
            f.write("\n")
    if lock != json.loads(path_lock.read_text(encoding="utf8")):
        raise SystemExit("Benchmark mismatch")
    out = ROOT / lock["version"]
    out.mkdir(exist_ok=True)
    for name, content in data.items():
        path = out / f"{name}.jsonl"
        if path.exists() and path.read_bytes() != content:
            raise SystemExit(f"Local content mismatch: {path}")
        if not path.exists():
            path.write_bytes(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Create the initial lock once")
    args = parser.parse_args()
    lock, data = generate()
    save(lock, data, LOCK, args.init)
    print({k: v for k, v in lock.items() if k not in ("question_ids", "sha256")})
