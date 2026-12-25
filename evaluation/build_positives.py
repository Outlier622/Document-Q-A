"""One positive per uniquely annotated train question/passage link."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.extract_train_evidence import OUT
from evaluation.fetch_reranker import MODEL, PATH, REVISION
from evaluation.split_qasper import MANIFEST

SOURCE = OUT / "train-evidence-v1.jsonl"
DEST = OUT / "train-positives-v1.jsonl"
BASELINE = Path(__file__).parent / "baselines/train-evidence-v1.json"


def positive_pairs(rows, allowed):
    seen = set()
    for row in rows:
        doc, qid, query = row["document_id"], row["question_id"], row["query"]
        if (row["split"] != "train" or doc not in allowed or qid in seen
                or not qid or not query.strip() or not row["evidence"]):
            raise ValueError(f"Invalid training question {qid}")
        seen.add(qid)
        used = set()
        for item in row["evidence"]:
            pid = item["passage_id"]
            if (not pid.startswith(doc + ":") or pid in used or not item["text"].strip()
                    or not item["annotation_ids"]):
                raise ValueError(f"Invalid evidence {qid}/{pid}")
            used.add(pid)
            yield dict(schema_version=1, split="train", document_id=doc, question_id=qid,
                       passage_id=pid, query=query, passage=item["text"], label=1,
                       kind=item["kind"], section=item["section"],
                       annotation_ids=item["annotation_ids"])


def build():
    from tokenizers import Tokenizer

    expected = json.loads(BASELINE.read_bytes())
    splits = json.loads(MANIFEST.read_bytes())["splits"]
    allowed = set(splits["train"]["document_ids"])
    raw = SOURCE.read_bytes()
    if (sha256(raw).hexdigest() != expected["data_sha256"]
            or splits["train"]["membership_sha256"] != expected["membership_sha256"]
            or any(allowed.intersection(splits[s]["document_ids"]) for s in ("dev", "test"))):
        raise ValueError("Training data or split mismatch")
    pairs = list(positive_pairs(map(json.loads, raw.splitlines()), allowed))
    kinds = Counter(p["kind"] for p in pairs)
    counts = Counter(p["question_id"] for p in pairs)
    if (len(pairs) != expected["query_passage_links"] or len(counts) != expected["retained_queries"]
            or kinds != expected["kinds"]):
        raise ValueError("Positive pair counts differ from step 25")

    tokenizer = Tokenizer.from_file(str(PATH / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    limit = json.loads((PATH / "config.json").read_bytes())["max_position_embeddings"]
    for start in range(0, len(pairs), 128):
        batch = pairs[start:start+128]
        encodings = tokenizer.encode_batch([(p["query"], p["passage"]) for p in batch])
        for pair, encoding in zip(batch, encodings, strict=True):
            pair["pair_tokens"] = len(encoding.ids)
            pair["over_limit"] = len(encoding.ids) > limit

    with TemporaryDirectory(dir=OUT) as tmp:
        target = Path(tmp) / DEST.name
        with target.open("w", encoding="utf8", newline="\n") as stream:
            for pair in pairs:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        digest = sha256(target.read_bytes()).hexdigest()
        target.replace(DEST)
    return dict(split="train", label=1, documents=len({p["document_id"] for p in pairs}),
                queries=len(counts), positives=len(pairs), kinds=kinds,
                multi_positive_queries=sum(n > 1 for n in counts.values()),
                model=MODEL, revision=REVISION, token_limit=limit,
                over_limit=sum(p["over_limit"] for p in pairs),
                max_pair_tokens=max(p["pair_tokens"] for p in pairs),
                source_sha256=expected["data_sha256"], data_sha256=digest)


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
