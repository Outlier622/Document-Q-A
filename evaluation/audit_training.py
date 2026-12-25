"""Offline step 29. Check frozen samples and emit review candidates without relabeling."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re

from evaluation.build_positives import BASELINE, OUT
from evaluation.split_qasper import MANIFEST, build_manifest, fingerprint

FILES = {"positive": "positives", "random": "random-negatives", "hard": "hard-negatives"}


def records(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def matches(text, references):
    """Match complete normalized phrases, keeping short answers separate."""
    passage = " " + " ".join(tokens(text)) + " "
    flags = set()
    for ref in references:
        if ref["kind"] not in ("extractive", "abstractive"):
            continue
        answers = ref["value"] if ref["kind"] == "extractive" else [ref["value"]]
        for answer in answers:
            words = tokens(answer)
            if words and " " + " ".join(words) + " " in passage:
                flags.add("long_answer" if len(words) >= 3 else "short_answer")
    return flags


def check(row, source, q, passage):
    pid = row["passage_id"]
    if (row["split"] != "train" or row["document_id"] != q["document_id"]
            or row["query"] != q["question"] or row["passage"] != passage["text"]
            or row["kind"] != passage["kind"] or row["section"] != passage["section"]
            or type(row["label"]) is not int or row["label"] != int(source == "positive")
            or row.get("negative_type", "positive") != source
            or row["over_limit"] != (row["pair_tokens"] > 512)):
        raise ValueError(f"Source or label mismatch: {q['question_id']} {pid}")
    refs = q["references"]
    unique = {r["annotation_id"] for r in refs for e in r["evidence"]
              if e["candidate_ids"] == [pid]}
    if any(r["kind"] == "unanswerable" for r in refs):
        raise ValueError("Disputed or unanswerable training query")
    if source == "positive":
        if not unique or unique != set(row["annotation_ids"]):
            raise ValueError("Unsubstantiated positive")
    elif any(pid in e["candidate_ids"] for r in refs for e in r["evidence"]):
        raise ValueError("Negative overlaps annotated or ambiguous evidence")


def heldout(split, rows):
    folder = OUT.parent / "normalized"
    prompts = defaultdict(set)
    for q in records(folder / f"{split}.questions.jsonl"):
        prompts[fingerprint(q["question"])].add(q["document_id"])
    passages = defaultdict(set)
    for doc in records(folder / f"{split}.documents.jsonl"):
        for p in doc["passages"]:
            key = fingerprint(p["text"])
            if key:
                passages[key].add(doc["document_id"])
    shared, pairs, kinds = set(), set(), Counter()
    for row in rows:
        query = fingerprint(row["query"])
        text = fingerprint(row["passage"])
        if query in prompts:
            shared.add(query)
        if text in passages:
            kinds[row["kind"]] += 1
            if prompts.get(query, set()) & passages[text]:
                pairs.add((row["question_id"], row["passage_id"]))
    return dict(shared_prompt_forms=len(shared), shared_passage_rows=kinds,
                shared_input_pairs=len(pairs)), pairs


def screen(rows, review):
    """Conservative alternative. Keep only queries with both classes."""
    flagged = {(r["question_id"], r["passage_id"]) for r in review}
    seen, kept = set(), []
    classes = defaultdict(set)
    for row in rows:
        key = fingerprint(row["query"]), fingerprint(row["passage"])
        if (row["question_id"], row["passage_id"]) in flagged or key in seen:
            continue
        seen.add(key)
        kept.append(row)
        classes[row["question_id"]].add(row["label"])
    return [row for row in kept if classes[row["question_id"]] == {0, 1}]


def audit():
    manifest = build_manifest()
    if manifest != json.loads(MANIFEST.read_bytes()):
        raise ValueError("Split manifest changed")
    folder = OUT.parent / "normalized"
    questions = {q["question_id"]: q for q in records(folder / "train.questions.jsonl")}
    docs = {d["document_id"]: {p["passage_id"]: p for p in d["passages"]}
            for d in records(folder / "train.documents.jsonl")}
    inputs, counts, over = {}, Counter(), Counter()
    unique, labels, rows = set(), defaultdict(set), []
    for source, name in FILES.items():
        path = OUT / f"train-{name}-v1.jsonl"
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != json.loads(BASELINE.with_name(path.stem + ".json").read_bytes())["data_sha256"]:
            raise ValueError(f"Changed sample file: {source}")
        inputs[source] = digest
        for row in records(path):
            key = row["question_id"], row["passage_id"]
            if key in unique:
                raise ValueError(f"Duplicate question/passage IDs: {key}")
            unique.add(key)
            check(row, source, questions[key[0]], docs[row["document_id"]][key[1]])
            if row["over_limit"]:
                over[source] += 1
                continue
            counts[source] += 1
            labels[fingerprint(row["query"]), fingerprint(row["passage"])].add(row["label"])
            rows.append(row)

    overlaps, shared = {}, set()
    for split in ("dev", "test"):
        overlaps[split], pairs = heldout(split, rows)
        shared.update(pairs)
    review, reasons = [], defaultdict(Counter)
    for row in rows:
        qid, pid = row["question_id"], row["passage_id"]
        refs = questions[qid]["references"]
        source = row.get("negative_type", "positive")
        flags = set()
        if (qid, pid) in shared:
            flags.add("shared_input")
        if len(labels[fingerprint(row["query"]), fingerprint(row["passage"])]) > 1:
            flags.add("conflicting_labels")
        if row["label"] == 0:
            flags.update(matches(row["passage"], refs))
        elif row["kind"] == "heading":
            flags.add("heading_only")
        if flags:
            reasons[source].update(sorted(flags))
            review.append(dict(source=source, reasons=sorted(flags), document_id=row["document_id"],
                               question_id=qid, passage_id=pid, query=row["query"],
                               passage=row["passage"], answers=[r["value"] for r in refs]))
    path = OUT / "train-review-v1.jsonl"
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for item in review:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    screened = screen(rows, review)
    output = OUT / "train-screened-v1.jsonl"
    with output.open("w", encoding="utf8", newline="\n") as stream:
        for row in screened:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(input_sha256=inputs, raw_rows=len(unique), over_limit=over, eligible=counts,
                screened=Counter(r.get("negative_type", "positive") for r in screened),
                screened_queries=len({r["question_id"] for r in screened}),
                screened_rows=len(screened), screened_sha256=sha256(output.read_bytes()).hexdigest(),
                queries=len({r["question_id"] for r in rows}), overlaps=overlaps,
                shared_prompts_all_splits=manifest["shared_prompt_count"],
                repeated_normalized_inputs=len(rows)-len(labels),
                conflicting_inputs=sum(len(v) > 1 for v in labels.values()),
                review_rows=len(review), review_by_source=Counter(i["source"] for i in review),
                reasons=reasons, review_sha256=sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
