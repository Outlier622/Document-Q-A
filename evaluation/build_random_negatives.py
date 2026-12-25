"""Deterministic same-paper random negatives for length-eligible positives."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.build_positives import BASELINE, DEST as POSITIVES, OUT, SOURCE
from evaluation.fetch_reranker import PATH, REVISION
from evaluation.records import Document, Question
from evaluation.split_qasper import MANIFEST

DEST = OUT / "train-random-negatives-v1.jsonl"
SEED = 27


def canonical(text):
    return " ".join(text.casefold().split())


def sample(row, passages, blocked, count, tokenizer, limit, seed=SEED):
    qid, query = row["question_id"], row["query"]
    excluded = {p["passage_id"] for p in row["evidence"]} | {
        pid for item in row["unresolved"] for pid in item["candidate_ids"]}
    seen = set(blocked)
    seen.update(canonical(p.text) for p in passages if p.passage_id in excluded)

    def priority(p):
        return sha256(f"{seed}\0{qid}\0{p.passage_id}".encode()).digest()

    result = []
    for p in sorted(passages, key=priority):
        if len(result) == count:
            break
        key = canonical(p.text)
        if p.kind != "paragraph" or not key or key in seen or p.passage_id in excluded:
            continue
        tokens = len(tokenizer.encode(query, p.text).ids)
        if tokens > limit:
            continue
        seen.add(key)
        result.append(dict(schema_version=1, split="train", document_id=row["document_id"],
                           question_id=qid, passage_id=p.passage_id, query=query, passage=p.text,
                           label=0, negative_type="random", kind=p.kind, section=p.section,
                           pair_tokens=tokens, over_limit=False))
    return result


def build():
    from tokenizers import Tokenizer

    meta = json.loads(BASELINE.with_name("train-positives-v1.json").read_bytes())
    raw, positives = SOURCE.read_bytes(), POSITIVES.read_bytes()
    if (sha256(raw).hexdigest() != meta["source_sha256"]
            or sha256(positives).hexdigest() != meta["data_sha256"]
            or meta["revision"] != REVISION):
        raise ValueError("Changed evidence, positives or tokenizer")
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    allowed = set(splits["train"]["document_ids"])
    if any(allowed.intersection(splits[s]["document_ids"]) for s in ("dev", "test")):
        raise ValueError("Training split overlaps held-out papers")
    counts = Counter(p["question_id"] for p in map(json.loads, positives.splitlines())
                     if not p["over_limit"])
    groups = defaultdict(list)
    for row in map(json.loads, raw.splitlines()):
        if row["split"] != "train" or row["document_id"] not in allowed:
            raise ValueError("Unexpected training paper")
        if row["question_id"] in counts:
            groups[row["document_id"]].append(row)

    folder = OUT.parent / "normalized"
    blocked = defaultdict(set)
    with (folder / "train.questions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            q = Question.model_validate_json(line)
            for ref in q.references:
                for evidence in ref.evidence:
                    blocked[canonical(q.question)].add(
                        canonical(evidence.text.removeprefix("FLOAT SELECTED:")))

    tokenizer = Tokenizer.from_file(str(PATH / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    pairs, shortages = [], {}
    with (folder / "train.documents.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            doc = Document.model_validate_json(line)
            for row in groups.pop(doc.document_id, []):
                qid = row["question_id"]
                batch = sample(row, doc.passages, blocked[canonical(row["query"])],
                               counts[qid], tokenizer, meta["token_limit"])
                pairs.extend(batch)
                if len(batch) < counts[qid]:
                    shortages[qid] = counts[qid] - len(batch)
    if groups or len(pairs) + sum(shortages.values()) != counts.total():
        raise ValueError("Incomplete training corpus")
    with TemporaryDirectory(dir=OUT) as tmp:
        target = Path(tmp) / DEST.name
        with target.open("w", encoding="utf8", newline="\n") as stream:
            for pair in pairs:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        digest = sha256(target.read_bytes()).hexdigest()
        target.replace(DEST)
    return dict(split="train", label=0, seed=SEED, strategy="same-paper paragraph",
                documents=len({p["document_id"] for p in pairs}),
                queries=len({p["question_id"] for p in pairs}), eligible_queries=len(counts),
                requested=counts.total(), negatives=len(pairs), shortfall=sum(shortages.values()),
                short_queries=len(shortages), token_limit=meta["token_limit"],
                max_pair_tokens=max(p["pair_tokens"] for p in pairs),
                positives_sha256=meta["data_sha256"], data_sha256=digest)


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
