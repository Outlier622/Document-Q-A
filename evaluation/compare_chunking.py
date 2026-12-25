"""Offline comparison on dev only. Count annotations, not retrieval hits."""
from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.processing.structure_chunking import StructureSplitter, local_minilm
from evaluation.fixed_baseline import REPORT, FixedSplitter, window_document
from evaluation.qasper import ROOT
from evaluation.records import Document, Question
from evaluation.split_qasper import MANIFEST


def measure():
    fixed = json.loads(REPORT.read_bytes())
    size, overlap = fixed["size"], fixed["overlap"]
    lock = json.loads(MANIFEST.read_bytes())["splits"]["dev"]
    folder = ROOT / "normalized"
    documents = [Document.model_validate_json(line) for line in
                 (folder / "dev.documents.jsonl").read_bytes().splitlines()]
    if sorted(d.document_id for d in documents) != lock["document_ids"]:
        raise ValueError("Dev document membership changed")
    recursive = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", "।", " ", ""], add_start_index=True)
    structure = StructureSplitter(size)
    semantic = StructureSplitter(size, encoder=local_minilm())
    names = ["fixed", "recursive", "structure", "semantic"]
    intact = {name: set() for name in names}
    counts = {name: Counter() for name in names}
    digest = sha256()
    for doc in documents:
        chunks, positions, source = window_document(doc, FixedSplitter(size, overlap))
        spans = []
        for p in doc.passages:
            if p.passage_id not in positions:
                continue
            a, b = positions[p.passage_id]
            # Section ID also distinguishes repeated or missing section titles.
            section = p.passage_id.rsplit(":p", 1)[0] if p.kind == "paragraph" else p.passage_id
            spans.append(dict(start=a, end=b, section=section, heading=p.kind == "heading",
                              pid=p.passage_id))
        for name, windows in zip(names, [chunks, recursive.create_documents([source]),
                                         structure.split(source, spans), semantic.split(source, spans)]):
            cursor = 0
            for c in windows:
                text = c.page_content
                start = c.metadata["start_index"]
                end = start + len(text)
                if (not 0 <= start < end <= len(source) or len(text) > size or
                        source[start:end] != text or source[cursor:start].strip() or end <= cursor):
                    raise ValueError(f"Invalid offsets or gap: {doc.document_id} {name}")
                if name == "fixed":
                    digest.update((c.metadata["chunk_id"] + "\0" + text + "\0").encode())
                counts[name].update(windows=1, chars=len(text), repeated=max(0, cursor-start))
                cursor = end
                for span in spans:
                    if start <= span["start"] and span["end"] <= end:
                        intact[name].add(span["pid"])
            if source[cursor:].strip():
                raise ValueError("Missing document tail")
    if digest.hexdigest() != fixed["window_sha256"]:
        raise ValueError("Phase 15 source or window mismatch")

    membership = sha256()
    evidence = []
    for line in (folder / "dev.questions.jsonl").read_bytes().splitlines():
        q = Question.model_validate_json(line)
        membership.update(f"{q.document_id}\t{q.question_id}\n".encode())
        evidence.extend(e.candidate_ids[0] for r in q.references for e in r.evidence if e.status == "unique")
    if membership.hexdigest() != lock["membership_sha256"] or len(evidence) != fixed["evidence"]:
        raise ValueError("Dev question membership or evidence count changed")
    for name, stats in counts.items():
        stats["intact"] = sum(pid in intact[name] for pid in evidence)
        stats["intact_rate"] = stats["intact"] / len(evidence)
        stats["average_chars"] = stats["chars"] / stats["windows"]
    if counts["fixed"]["intact"] != fixed["intact"]:
        raise ValueError("Phase 15 evidence mismatch")
    return dict(split="dev", documents=len(documents), evidence=len(evidence), max_chars=size,
                encoder="sentence-transformers/all-MiniLM-L6-v2", threshold=semantic.threshold,
                results=counts)


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
