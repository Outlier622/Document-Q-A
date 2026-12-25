"""Mine high-ranked unannotated paragraphs from the same training paper."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from app.services.bm25 import BM25Index
from app.services.dense_index import DenseIndex
from app.services.hybrid_index import rrf
from evaluation.build_positives import BASELINE, OUT
from evaluation.build_random_negatives import DEST as RANDOM, canonical
from evaluation.fetch_reranker import PATH, REVISION as TOKENIZER_REVISION
from evaluation.records import Question
from evaluation.train_vectors import REVISION, corpus, load_vectors

DEST = OUT / "train-hard-negatives-v1.jsonl"
DEPTH = 10
CONSTANT = 60


class CachedEncoder:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, texts, **kwargs):
        return [self.vectors[t] for t in texts]


def rankings(sparse, dense, query):
    def top(index):
        return [(doc.metadata["chunk_id"], score)
                for doc, score in index.similarity_search_with_score(query, k=DEPTH)]

    a, b = top(sparse), top(dense)
    return dict(bm25=a, faiss=b, rrf=rrf(a, b, k=DEPTH, constant=CONSTANT))


def select(doc, qid, query, passages, hits, blocked_ids, blocked_texts, quota, tokenizer, limit):
    ranks = {name: {pid: rank for rank, (pid, _) in enumerate(items, 1)}
             for name, items in hits.items()}
    seen = set(blocked_texts)
    seen.update(canonical(p.text) for pid, p in passages.items() if pid in blocked_ids)
    chosen = []
    for pid, score in hits["rrf"][:DEPTH]:
        if len(chosen) == quota:
            break
        p = passages[pid]
        text = canonical(p.text)
        if pid in blocked_ids or not text or text in seen:
            continue
        length = len(tokenizer.encode(query, p.text).ids)
        if length > limit:
            continue
        seen.add(text)
        chosen.append(dict(schema_version=1, split="train", document_id=doc, question_id=qid,
                           passage_id=pid, query=query, passage=p.text, label=0,
                           negative_type="hard", kind=p.kind, section=p.section,
                           pair_tokens=length, over_limit=False, rrf_score=score,
                           ranks={name: index.get(pid) for name, index in ranks.items()}))
    return chosen


def exclusions():
    meta = json.loads(BASELINE.with_name("train-positives-v1.json").read_bytes())
    control = json.loads(BASELINE.with_name("train-random-negatives-v1.json").read_bytes())
    raw = RANDOM.read_bytes()
    if (sha256(raw).hexdigest() != control["data_sha256"]
            or control["positives_sha256"] != meta["data_sha256"]
            or meta["revision"] != TOKENIZER_REVISION):
        raise ValueError("Mismatched sampling inputs")
    blocked_ids, blocked_texts = defaultdict(set), defaultdict(set)
    with (OUT.parent / "normalized/train.questions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            q = Question.model_validate_json(line)
            for ref in q.references:
                for item in ref.evidence:
                    blocked_ids[q.question_id].update(item.candidate_ids)
                    blocked_texts[canonical(q.question)].add(
                        canonical(item.text.removeprefix("FLOAT SELECTED:")))
    quotas = Counter()
    for pair in map(json.loads, raw.splitlines()):
        quotas[pair["question_id"]] += 1
        blocked_ids[pair["question_id"]].add(pair["passage_id"])
        blocked_texts[canonical(pair["query"])].add(canonical(pair["passage"]))
    return quotas, blocked_ids, blocked_texts, meta, control


def build():
    from tokenizers import Tokenizer

    quotas, ids, texts, meta, control = exclusions()
    encoder = CachedEncoder(load_vectors())
    tokenizer = Tokenizer.from_file(str(PATH / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    pairs, audit = [], []
    for doc, paragraphs, queries in corpus():
        by_id = {p.passage_id: p for p in paragraphs}
        chunks = [SimpleNamespace(page_content=p.text,
                  metadata=dict(document_id=doc, chunk_id=p.passage_id)) for p in paragraphs]
        sparse, dense = BM25Index(chunks), DenseIndex(chunks, encoder)
        for qid, query in queries.items():
            hits = rankings(sparse, dense, query)
            chosen = select(doc, qid, query, by_id, hits, ids[qid], texts[canonical(query)],
                            quotas[qid], tokenizer, meta["token_limit"])
            pairs.extend(chosen)
            audit.append(dict(document_id=doc, question_id=qid, rankings=hits,
                              requested=quotas[qid], selected=len(chosen)))
    if {a["question_id"] for a in audit} != quotas.keys() or len(audit) != len(quotas):
        raise ValueError("Unpaired questions")
    with TemporaryDirectory(dir=OUT) as tmp:
        for path, rows in ((OUT / "train-hard-rankings-v1.jsonl", audit), (DEST, pairs)):
            target = Path(tmp) / path.name
            with target.open("w", encoding="utf8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            target.replace(path)
    return dict(split="train", label=0, strategy="same-paper paragraph", depth=DEPTH,
                rrf_constant=CONSTANT, model="BAAI/bge-small-en-v1.5", revision=REVISION,
                documents=len({p["document_id"] for p in pairs}), eligible_queries=len(quotas),
                queries=sum(a["selected"] > 0 for a in audit), requested=quotas.total(),
                negatives=len(pairs), shortfall=quotas.total()-len(pairs),
                short_queries=sum(a["selected"] < a["requested"] for a in audit),
                rrf_ranks=Counter(p["ranks"]["rrf"] for p in pairs),
                sources=Counter("+".join(n for n in ("bm25", "faiss") if p["ranks"][n])
                                for p in pairs),
                max_pair_tokens=max(p["pair_tokens"] for p in pairs),
                random_sha256=control["data_sha256"], positives_sha256=meta["data_sha256"],
                data_sha256=sha256(DEST.read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
