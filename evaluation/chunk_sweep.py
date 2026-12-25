"""Offline dev sweep. Inspect the MiniLM-visible prefix as well as full chunks."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.processing.structure_chunking import StructureSplitter, local_minilm
from evaluation.sweep_embeddings import CACHE, VectorCache, corpus
from evaluation.fixed_baseline import FixedSplitter, REPORT
from evaluation.qasper import ROOT
from evaluation.records import Question
from evaluation.split_qasper import MANIFEST

SIZES = (256, 512, 768, 1000, 1500, 2000)
RATES = (0, 10, 20, 30)
THRESHOLDS = (.2, .35, .5, .65)


def grid():
    for size in SIZES:
        for name in ("fixed", "recursive"):
            for rate in RATES:
                yield name, size, rate, None
        yield "structure", size, 0, None
        for threshold in THRESHOLDS:
            yield "semantic", size, 0, threshold


def evidence():
    digest = sha256()
    weights = Counter()
    for line in (ROOT / "normalized/dev.questions.jsonl").read_bytes().splitlines():
        q = Question.model_validate_json(line)
        digest.update(f"{q.document_id}\t{q.question_id}\n".encode())
        weights.update(e.candidate_ids[0] for ref in q.references for e in ref.evidence
                       if e.status == "unique")
    if (digest.hexdigest() != json.loads(MANIFEST.read_bytes())["splits"]["dev"]["membership_sha256"]
            or sum(weights.values()) != json.loads(REPORT.read_bytes())["evidence"]):
        raise ValueError("Dev annotations changed")
    return weights


def make_splitter(name, size, overlap, threshold, cache):
    if name == "fixed":
        splitter = FixedSplitter(size, overlap)
        return lambda text, spans: splitter.split(text)
    if name == "recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
            separators=["\n\n", "\n", "।", " ", ""], add_start_index=True)
        return lambda text, spans: splitter.create_documents([text])
    if name == "structure":
        return StructureSplitter(size).split
    if name != "semantic" or cache is None:
        raise ValueError("Semantic sweep needs cached vectors")
    return StructureSplitter(size, cache, threshold).split


def visible_prefixes(texts, tokenizer, limit):
    encoded = tokenizer(texts, truncation=True, max_length=limit, padding=False,
                        return_offsets_mapping=True, return_special_tokens_mask=True)
    for text, offsets, specials in zip(texts, encoded["offset_mapping"],
                                       encoded["special_tokens_mask"], strict=True):
        end = max((b for (_, b), special in zip(offsets, specials) if not special), default=0)
        yield end if text[end:].strip() else len(text)


def measure(params, data, weights, model, cache):
    name, size, rate, threshold = params
    overlap = size * rate // 100
    split = make_splitter(name, size, overlap, threshold, cache)
    if cache is not None:
        cache.used.clear()
    intact, visible = set(), set()
    counts = Counter()
    seconds = 0
    for uid, (text, spans) in data.items():
        start = perf_counter()
        chunks = list(split(text, spans))
        seconds += perf_counter() - start
        prefixes = visible_prefixes([c.page_content for c in chunks], model.tokenizer,
                                     model.max_seq_length)
        relevant = [s for s in spans if s["pid"] in weights]
        cursor = 0
        for c, prefix in zip(chunks, prefixes, strict=True):
            a = c.metadata["start_index"]
            n = len(c.page_content)
            b = a + n
            if (not 0 <= a < b <= len(text) or n > size or b <= cursor
                    or text[cursor:a].strip() or text[a:b] != c.page_content):
                raise ValueError(f"Invalid chunk: {params} {uid} {a} {b} {cursor}")
            counts.update(windows=1, chars=n, repeated=max(0, cursor-a), truncated=int(prefix < n))
            cursor = b
            for s in relevant:
                if a <= s["start"] and s["end"] <= b:
                    intact.add(s["pid"])
                    if s["end"] <= a + prefix:
                        visible.add(s["pid"])
        if text[cursor:].strip():
            raise ValueError("Missing tail")
    n = sum(weights.values())
    raw = sum(weights[k] for k in intact)
    kept = sum(weights[k] for k in visible)
    return dict(strategy=name, size=size, overlap_pct=rate, overlap_chars=overlap,
                threshold=threshold, windows=counts["windows"], emitted_chars=counts["chars"],
                repeated_chars=counts["repeated"], truncated=counts["truncated"],
                evidence=n, intact=raw, visible=kept, intact_rate=round(raw/n, 6),
                visible_rate=round(kept/n, 6), split_seconds=round(seconds, 4),
                encoded_paragraphs=len(cache.used) if cache else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["lexical", "semantic"])
    parser.add_argument("output")
    args = parser.parse_args()
    data, weights = corpus(), evidence()
    model = local_minilm()
    print("Token limit:", model.max_seq_length, flush=True)
    cache = None
    if args.group == "semantic":
        cache = VectorCache()
        with np.load(CACHE, allow_pickle=False) as saved:
            cache.vectors.update(zip(saved["keys"], saved["vectors"], strict=True))
    with open(args.output, "w", newline="", encoding="utf8") as stream:
        writer = None
        for params in grid():
            if (params[0] == "semantic") != (cache is not None):
                continue
            row = measure(params, data, weights, model, cache)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(params, row["windows"], row["visible"], flush=True)


if __name__ == "__main__":
    main()
