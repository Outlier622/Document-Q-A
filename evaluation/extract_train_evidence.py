"""Export grouped QASPER train queries and uniquely linked official evidence."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.normalize_qasper import normalize_paper
from evaluation.qasper import ROOT, load_split
from evaluation.split_qasper import MANIFEST

OUT = ROOT / "training"


def extract(doc, q):
    q.check_document(doc)
    flags = {r.kind == "unanswerable" for r in q.references}
    if True in flags:
        return None, "disputed" if len(flags) > 1 else "unanswerable"
    linked = defaultdict(set)
    unresolved = []
    for ref in q.references:
        for item in ref.evidence:
            if item.status == "unique":
                linked[item.candidate_ids[0]].add(ref.annotation_id)
            else:
                unresolved.append(dict(annotation_id=ref.annotation_id, status=item.status,
                                       candidate_ids=item.candidate_ids))
    if not linked:
        return None, "no_unique_evidence"
    evidence = [dict(passage_id=p.passage_id, kind=p.kind, section=p.section, text=p.text,
                     annotation_ids=sorted(linked[p.passage_id]))
                for p in doc.passages if p.passage_id in linked]
    return dict(schema_version=1, split="train", document_id=doc.document_id,
                question_id=q.question_id, query=q.question, evidence=evidence,
                unresolved=unresolved), None


def export():
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    train = splits["train"]
    allowed = set(train["document_ids"])
    if any(allowed.intersection(splits[s]["document_ids"]) for s in ("dev", "test")):
        raise ValueError("Overlapping document splits")
    membership = sha256()
    excluded, kinds, unresolved = Counter(), Counter(), Counter()
    documents, retained, questions = set(), set(), set()
    multiple = partial = 0
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        data = folder / "train-evidence-v1.jsonl"
        rejects = folder / "train-excluded-v1.jsonl"
        with data.open("w", encoding="utf8", newline="\n") as out, rejects.open(
                "w", encoding="utf8", newline="\n") as skip:
            for key, paper in load_split("train").items():
                doc, rows = normalize_paper(key, paper)
                if doc.document_id not in allowed:
                    raise ValueError("Unexpected training paper")
                documents.add(doc.document_id)
                for q in rows:
                    if q.question_id in questions:
                        raise ValueError("Duplicate question")
                    questions.add(q.question_id)
                    membership.update(f"{doc.document_id}\t{q.question_id}\n".encode())
                    row, reason = extract(doc, q)
                    if reason:
                        excluded[reason] += 1
                        skip.write(json.dumps(dict(document_id=doc.document_id,
                            question_id=q.question_id, reason=reason)) + "\n")
                        continue
                    retained.add(doc.document_id)
                    multiple += len(row["evidence"]) > 1
                    partial += bool(row["unresolved"])
                    unresolved.update(e["status"] for e in row["unresolved"])
                    kinds.update(e["kind"] for e in row["evidence"])
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if (documents != allowed or len(questions) != train["questions"]
                or membership.hexdigest() != train["membership_sha256"]):
            raise ValueError("Train membership mismatch")
        summary = dict(source="qasper-v0.3", split="train", documents=len(documents),
                       questions=len(questions), retained_documents=len(retained),
                       retained_queries=len(questions)-sum(excluded.values()), excluded=excluded,
                       query_passage_links=sum(kinds.values()), kinds=kinds,
                       multi_evidence_queries=multiple, partially_resolved_queries=partial,
                       unresolved_in_retained=unresolved, membership_sha256=membership.hexdigest(),
                       data_sha256=sha256(data.read_bytes()).hexdigest())
        for path in (data, rejects):
            path.replace(OUT / path.name)
        return summary


if __name__ == "__main__":
    print(json.dumps(export(), indent=2))
