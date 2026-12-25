"""Offline, document-local fixed windows on QASPER dev. No model calls."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from app.processing.fixed_chunking import FixedSplitter
from evaluation.qasper import ROOT
from evaluation.records import Document, Question
from evaluation.split_qasper import MANIFEST

REPORT = Path(__file__).parent / "baselines" / "fixed-dev-v1.json"


def window_document(doc, splitter):
    """Use the phase-one whitespace convention. Return spans for scoring only."""
    parts, spans, offset = [], {}, 0
    for p in doc.passages:
        text = re.sub(r"\s+", " ", p.text).strip()
        if text:
            spans[p.passage_id] = (offset, offset + len(text))
            parts.append(text)
            offset += len(text) + 1
    source = " ".join(parts)
    chunks = list(splitter.split(source))
    for c in chunks:
        m = c.metadata
        start, end = m["start_index"], m["end_index"]
        m.update(document_id=doc.document_id, title=doc.title, page=None,
                 chunk_id=f"{doc.document_id}:fixed:{splitter.size}:{splitter.overlap}:{start}",
                 passages=[pid for pid, (a, b) in spans.items() if a < end and b > start])
    return chunks, spans, source


def measure():
    splitter = FixedSplitter()
    lock = json.loads(MANIFEST.read_bytes())["splits"]["dev"]
    folder = ROOT / "normalized"
    docs = {}
    intact, lengths = set(), {}
    counts = Counter()
    signature = sha256()
    membership = sha256()
    with (folder / "dev.documents.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            doc = Document.model_validate_json(line)
            uid = doc.document_id
            docs[uid] = doc
            chunks, spans, text = window_document(doc, splitter)
            restored = "".join(c.page_content[splitter.overlap if i else 0:]
                               for i, c in enumerate(chunks))
            if restored != text or not chunks:
                raise ValueError(f"Coverage error in {uid}")
            counts.update(documents=1, windows=len(chunks), source_chars=len(text),
                          emitted_chars=sum(len(c.page_content) for c in chunks),
                          full_windows=sum(len(c.page_content) == splitter.size for c in chunks))
            for c in chunks:
                m = c.metadata
                signature.update((m["chunk_id"] + "\0" + c.page_content + "\0").encode())
                for pid in m["passages"]:
                    a, b = spans[pid]
                    lengths[pid] = b - a
                    if m["start_index"] <= a and b <= m["end_index"]:
                        intact.add(pid)
    if sorted(docs) != lock["document_ids"] or counts["documents"] != len(docs):
        raise ValueError("Unexpected dev documents")
    with (folder / "dev.questions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            q = Question.model_validate_json(line)
            q.check_document(docs[q.document_id])
            membership.update(f"{q.document_id}\t{q.question_id}\n".encode())
            counts["questions"] += 1
            for ref in q.references:
                for e in ref.evidence:
                    if e.status != "unique":
                        counts["excluded_nonunique"] += 1
                        continue
                    pid = e.candidate_ids[0]
                    counts["evidence"] += 1
                    counts["intact"] += pid in intact
                    counts["oversize"] += lengths[pid] > splitter.size
    if membership.hexdigest() != lock["membership_sha256"]:
        raise ValueError("Unexpected dev questions")
    return dict(split="dev", size=splitter.size, overlap=splitter.overlap,
                stride=splitter.size - splitter.overlap, **counts,
                intact_rate=counts["intact"] / counts["evidence"],
                duplicate_fraction=1 - counts["source_chars"] / counts["emitted_chars"],
                window_sha256=signature.hexdigest())


if __name__ == "__main__":
    result = measure()
    print(json.dumps(result, indent=2))
    if result != json.loads(REPORT.read_bytes()):
        raise SystemExit("Fixed baseline mismatch")
