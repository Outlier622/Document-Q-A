"""Verify and freeze official QASPER document membership offline."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from evaluation.normalize_qasper import normalize_paper
from evaluation.qasper import COUNTS, ROOT, load_split, prepare
from evaluation.records import Document, Question

MANIFEST = Path(__file__).with_name("qasper_splits.json")


def fingerprint(text):
    normalized = re.sub(r"[\W_]+", "", text.casefold())
    return sha256(normalized.encode()).hexdigest() if normalized else None


class Audit:
    def __init__(self):
        self.owners = {}
        self.prompts = defaultdict(set)
        self.no_body = []

    def claim(self, field, key, split):
        if key:
            owner = self.owners.get((field, key))
            if owner is not None and (owner != split or field.endswith("_id")):
                raise ValueError(f"Duplicate {field}: {key} ({owner}, {split})")
            self.owners[field, key] = split

    def add(self, split, doc, questions):
        self.claim("document_id", doc.document_id, split)
        self.claim("title", fingerprint(doc.title), split)
        for kind in ("abstract", "paragraph"):
            key = fingerprint(" ".join(p.text for p in doc.passages if p.kind == kind))
            self.claim(kind, key, split)
            if kind == "paragraph" and not key:
                self.no_body.append(doc.document_id)
        for q in questions:
            q.check_document(doc)
            self.claim("question_id", q.question_id, split)
            self.prompts[fingerprint(q.question)].add(split)


def build_manifest():
    prepare()
    audit = Audit()
    splits = {}
    for split in COUNTS:
        folder = ROOT / "normalized"
        ids = []
        digest = sha256()
        count = 0
        with (folder / f"{split}.documents.jsonl").open(encoding="utf8") as docs, (
            folder / f"{split}.questions.jsonl"
        ).open(encoding="utf8") as rows:
            for key, paper in load_split(split).items():
                expected, refs = normalize_paper(key, paper)
                doc = Document.model_validate_json(docs.readline())
                questions = [Question.model_validate_json(rows.readline()) for _ in refs]
                if doc != expected or questions != refs:
                    raise ValueError(f"Normalized records differ from official {split}/{key}")
                audit.add(split, doc, questions)
                ids.append(doc.document_id)
                count += len(questions)
                for q in questions:
                    digest.update(f"{doc.document_id}\t{q.question_id}\n".encode())
            if docs.readline() or rows.readline():
                raise ValueError(f"Extra records in {split}")
        splits[split] = dict(document_ids=sorted(ids), questions=count,
                             membership_sha256=digest.hexdigest())
    return dict(source="qasper-v0.3", splits=splits, empty_body=audit.no_body,
                shared_prompt_count=sum(len(s) > 1 for s in audit.prompts.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true", help="Create the initial manifest once")
    args = parser.parse_args()
    result = build_manifest()
    if args.init:
        with MANIFEST.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    if result != json.loads(MANIFEST.read_text(encoding="utf8")):
        raise SystemExit("Split manifest mismatch")
    for name, info in result["splits"].items():
        print(name, len(info["document_ids"]), info["questions"])
    print("Shared prompt forms:", result["shared_prompt_count"])
    print("Empty bodies:", result["empty_body"])
