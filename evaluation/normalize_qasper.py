"""Export QASPER to local evaluation JSONL without selecting benchmark cases."""
import json
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
from pathlib import Path

from evaluation.qasper import COUNTS, ROOT, load_split, prepare
from evaluation.records import Document, Evidence, Passage, Question, Reference


def normalize_paper(paper_id, paper):
    doc_id = f"qasper:{paper_id}"
    passages = []
    lookup = defaultdict(list)

    def add(key, kind, text, **metadata):
        if not text:
            return
        pid = f"{doc_id}:{key}"
        passages.append(Passage(passage_id=pid, kind=kind, text=text, **metadata))
        lookup[(kind == "caption", " ".join(text.split()))].append(pid)

    add("title", "title", paper["title"])
    add("abstract", "abstract", paper["abstract"])
    for i, section in enumerate(paper["full_text"]):
        name = section["section_name"]
        add(f"s{i}", "heading", name)
        for j, text in enumerate(section["paragraphs"]):
            add(f"s{i}:p{j}", "paragraph", text, section=name)
    for i, fig in enumerate(paper["figures_and_tables"]):
        add(f"f{i}", "caption", fig["caption"], figure_file=fig["file"])
    doc = Document(document_id=doc_id, source="qasper-v0.3",
                   title=paper["title"], passages=passages)

    def link(text):
        prefix = "FLOAT SELECTED:"
        key = (text.startswith(prefix), " ".join(text.removeprefix(prefix).split()))
        return Evidence(text=text, candidate_ids=lookup.get(key, []))

    questions = []
    for qa in paper["qas"]:
        refs = []
        for row in qa["answers"]:
            a = row["answer"]
            choices = [
                ("unanswerable", None, a["unanswerable"]),
                ("yes_no", a["yes_no"], a["yes_no"] is not None),
                ("extractive", a["extractive_spans"], a["extractive_spans"]),
                ("abstractive", a["free_form_answer"], a["free_form_answer"]),
            ]
            [(kind, value)] = [(k, v) for k, v, active in choices if active]
            refs.append(Reference(annotation_id=row["annotation_id"], kind=kind,
                                  value=value, evidence=[link(e) for e in a["evidence"]],
                                  highlights=a["highlighted_evidence"]))
        q = Question(document_id=doc_id, question_id=qa["question_id"],
                     question=qa["question"], references=refs)
        q.check_document(doc)
        questions.append(q)
    return doc, questions


def export():
    prepare()
    out = ROOT / "normalized"
    out.mkdir(exist_ok=True)
    counts = Counter()
    seen = set()
    with TemporaryDirectory(dir=out) as folder:
        temp = Path(folder)
        for split in COUNTS:
            with (temp / f"{split}.documents.jsonl").open("w", encoding="utf8") as docs, (
                temp / f"{split}.questions.jsonl"
            ).open("w", encoding="utf8") as questions:
                for key, paper in load_split(split).items():
                    doc, cases = normalize_paper(key, paper)
                    for record, stream, uid in [(doc, docs, doc.document_id)] + [
                        (q, questions, q.question_id) for q in cases
                    ]:
                        if uid in seen:
                            raise ValueError(f"Duplicate ID {uid}")
                        seen.add(uid)
                        print(record.model_dump_json(), file=stream)
                    counts["documents"] += 1
                    counts["questions"] += len(cases)
                    for q in cases:
                        for ref in q.references:
                            counts[ref.kind] += 1
                            counts.update(e.status for e in ref.evidence)
        for path in temp.glob("*.jsonl"):
            path.replace(out / path.name)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    export()
