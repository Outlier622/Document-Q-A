# Evaluation package for `Outlier622/Document-Q-A`

This package is tailored to the repository's current implementation:

- three query labels: `DOCUMENT`, `FOLLOW_UP_DOCUMENT`, and `CONVERSATION_HISTORY`
- recent five turns for routing
- recent three turns for query rewriting
- FAISS similarity retrieval with `k=5`
- SQLite sessions with `ACTIVE` and `ENDED` states
- session-scoped paths under `app/data/sessions/{session_id}`

Copy the `evaluation/` folder into the repository root. Run every command from the repository root.

## 1. Conversational RAG ablation benchmark

This compares three systems on the same frozen cases:

- `baseline`: every query is sent directly to document RAG
- `router_only`: history queries are routed, but follow-ups are not rewritten
- `full`: current routing plus recent-turn rewriting

It produces:

- route accuracy and Macro F1
- Context Recall@5
- Context Precision@5
- deterministic fact accuracy
- retrieval bypass rate
- p50 and p95 end-to-end latency
- full-system versus baseline pairwise win rate

### Prepare the data

1. Upload PDFs through the existing application so each PDF has a FAISS index.
2. Copy `documents_manifest.example.json` to `documents_manifest.json` and map each logical document ID to its real FAISS path.
3. Copy `conversation_cases.example.jsonl` to `conversation_cases.jsonl`.
4. Use exact evidence sentences from the PDF for `gold_evidence`.
5. For every required fact, list acceptable literal patterns. This makes scoring deterministic and auditable.
6. Freeze the final test file before tuning prompts.

### Run

```bash
python evaluation/run_conversational_eval.py \
  --cases evaluation/datasets/conversation_cases.jsonl \
  --manifest evaluation/datasets/documents_manifest.json \
  --modes baseline router_only full \
  --top-k 5 \
  --repeats 1
```

Results:

```text
evaluation/results/conversation/per_case_results.csv
evaluation/results/conversation/summary.json
```

For a defensible resume result, use at least 90 frozen test queries. A practical split is 30 development cases and 90 frozen test cases. Do not tune prompts after examining frozen-test failures.

## 2. SQLite session reliability benchmark

This uses a separate benchmark database by default, so it does not alter `app/data/app.db`. It creates sessions concurrently, writes messages, launches fresh Python processes to simulate application restarts, validates order and content, tests document replacement, ends sessions, and verifies that ended sessions are not resumed.

```bash
python evaluation/run_session_reliability.py \
  --sessions 100 \
  --messages-per-session 5 \
  --workers 10 \
  --restart-cycles 10 \
  --reset-sessions 10
```

It produces measurable values such as:

- `N/N` sessions recovered
- `M/M` messages recovered
- lost, duplicated, or reordered messages
- p50, p95, and p99 SQLite operation latency
- ended-session resurrection count
- document-reset success rate

Result:

```text
evaluation/results/session/summary.json
```

## 3. API session isolation benchmark

Start the existing FastAPI backend first:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then run:

```bash
python evaluation/run_session_isolation.py \
  --base-url http://localhost:8000 \
  --sessions 20 \
  --workers 2
```

Twenty sessions create `20 × 19 = 380` cross-session document access attempts. Those requests should fail before Gemini inference because the victim document ID does not exist inside the attacker's session directory.

Add `--run-own-query` only when you also want to pay the Gemini cost and verify that each session can retrieve its own marker:

```bash
python evaluation/run_session_isolation.py \
  --sessions 20 \
  --workers 2 \
  --run-own-query
```

Results:

```text
evaluation/results/isolation/summary.json
evaluation/results/isolation/attempts.csv
```

### Security wording limitation

The current repository checks whether a `session_id` is active and scopes storage paths by that ID. Upload and query requests do not bind the session to a server-issued ownership token. Therefore, this benchmark supports the claim **session-scoped document isolation**, not **authenticated multi-user authorization**.

Do not write `token-bound ownership`, `authenticated tenant isolation`, or equivalent wording until the application adds a server-issued secret or authenticated user identity and verifies it on every upload, query, history, and end operation.

## Data that can become resume bullets

Only use values actually present in the generated JSON files. Examples of valid structures are:

```text
Evaluated query routing and recent-turn rewriting across N frozen queries from M PDFs, improving follow-up Recall@5 from A% to B% and fact accuracy from C% to D%, while bypassing document retrieval for E% of conversation-history requests.
```

```text
Validated SQLite-backed recovery across N sessions, M persisted messages, and R fresh-process restart cycles, restoring X/M messages with zero lost, duplicated, or reordered records and p95 session-operation latency of Y ms.
```

```text
Validated session-scoped storage across N anonymous sessions, rejecting A/A cross-session document queries and all ended-session operations with zero unique-marker leakage.
```

Do not fill these templates until the scripts have generated the actual values.

## Local QASPER v0.3

Data from Dasigi et al. (2021), [A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers](https://aclanthology.org/2021.naacl-main.365/).
[AllenAI metadata and SHA-256 checksums](https://huggingface.co/datasets/allenai/qasper/blob/main/dataset_infos.json).
Dataset license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

From the repository root in the rag_llm environment, run
`python -m evaluation.qasper --download` once to fetch missing public archives.
For offline setup, copy both official v0.3 archives into
`evaluation/datasets/qasper/` and run `python -m evaluation.qasper`.
The latter command also verifies the cached files offline. No AWS credentials,
model calls or new packages are needed. Raw data stays outside Git.

Use `from evaluation.qasper import load_split` and `load_split("dev")` to read
the original mapping keyed by paper ID. Only index document content.
Keep qas, annotations and evidence separate from retrieval inputs.

| Official split | Papers | Questions | Annotations |
| --- | ---: | ---: | ---: |
| train | 888 | 2593 | 2675 |
| dev | 281 | 1005 | 1764 |
| test | 416 | 1451 | 3554 |

Training paper 1801.07804 has an empty full_text list and is preserved.
These are structured papers without PDF page coordinates. No custom split
or benchmark subset has been selected.

## Evaluation records v1

Run `python -m evaluation.normalize_qasper` offline with rag_llm from the repo
root. The command verifies the original inputs and regenerates six files under
`evaluation/datasets/qasper/normalized/`, retaining the official split names.
Each UTF-8 line is one JSON record. No questions are sampled.

- Read *.documents.jsonl with `Document.model_validate_json(line)` from
  evaluation.records. Only these documents may enter retrieval. Ordered passages
  use stable source positions (s0:p0 = first section, first paragraph).
  PDF page numbers start at 1. Unknown pages stay null.
- Read *.questions.jsonl with `Question.model_validate_json(line)`.
  Join on document_id and call `question.check_document(document)`.
  Send only the question text and document ID to the system under test.
- Each reference preserves one annotation, its evidence and highlights.
  Values are span lists, free text, booleans or null for unanswerable.
  Never interpret false as missing. Annotations can disagree.
- Evidence retains raw text. Matching collapses whitespace and routes
  FLOAT SELECTED markers to captions. Use Evidence.status after loading.
  Only unique matches resolve a passage. Keep ambiguous candidates as
  alternatives, and review empty matches before scoring.

## Document splits

Keep the official v0.3 train, dev (validation) and test memberships. All
annotations and questions follow their paper. After normalization run
`python -m evaluation.split_qasper` in rag_llm. This offline check compares
every normalized record with its source, then verifies qasper_splits.json.
The membership hash covers document ID, tab, question ID and LF per question
in source order. The one-time --init option refuses to overwrite the manifest.

Document and question IDs must be unique. Nonempty titles, abstracts and
concatenated paragraph bodies must not match across splits after case folding
and stripping punctuation, underscores and whitespace. This check does not
detect paraphrases or near-duplicate papers. Shared question wording is
reported separately (123 distinct normalized forms across multiple splits).
Keep train paper 1801.07804 and its three questions for reproducibility,
but flag it as missing body text before mining training passages.
Use dev for tuning. Reserve test for independent evaluation. No subset drawn.

## QASPER-250 v1

After normalization, run `python -m evaluation.sample_qasper` offline.
The command checks the split manifest, regenerates the sample in memory and
verifies question IDs and file SHA-256 against qasper250-v1.json. It writes
missing files under evaluation/datasets/qasper/qasper250-v1/ and fails on
modified files. Use --init only when first freezing a new version.

Index documents.jsonl, submit inputs.jsonl with retrieval scoped to each
document_id, and reserve gold.jsonl for scoring. Do not tune on this set.
One question per paper maximizes coverage and changes selection probabilities.
Report this subset separately from full official test results.

Strata combine reference type agreement (mixed = multiple answerable types,
disputed = both answerable and unanswerable), multi-paragraph evidence
(at least one reference with two distinct uniquely mapped body paragraphs)
and document length tertile by whitespace token count over all passages.
Agreement on type does not imply agreement on answer. Multiple passages
do not prove multi-hop reasoning. Allocate 250 slots proportionally by
largest remainder, then match slots to distinct documents in deterministic
SHA-256 order salted with qasper250-v1. No predictions influence selection.

## Abstention supplement v1

Run `python -m evaluation.abstention` after normalization. It verifies the
frozen QASPER-250 files and writes 17 additional test cases under
evaluation/datasets/qasper/qasper-abstention-v1 using the same three files.
Each new paper is absent from the base sample. Require at least two distinct
annotation IDs, unanimous unanswerable labels, null answers and empty evidence
and highlights. Prefer more annotations per paper, breaking ties by question ID.
The lock also lists the 13 qualifying base IDs. Consensus is a dataset label,
not independent manual verification of the paper.

For document-only evaluation, mix the 17 inputs with the 250 original inputs
before inference. Never expose subset names, answer keys or labels to the model.
Report the original 250 separately. Measure correct refusals on the 30 consensus
items and false refusals on answerable controls. Keep 28 disputed cases separate.
The enriched 267-item distribution is not the original benchmark distribution.

## Cross-paragraph arithmetic v1

Run `python -m evaluation.reasoning` in rag_llm after normalization. This
checks both earlier sets, then verifies or restores qasper-reasoning-v1.
These six English questions are locally authored on six unused official test
papers. They are not original QASPER annotations. Report them separately from
the 250 base and 17 abstention examples. Together they cover 273 papers.

Use inputs.jsonl for prompts and scope retrieval to the matching document.
Keep gold.jsonl, source phrases and calculation rules out of model context.
Each answer is an integer string. The gold reference lists both supporting
paragraphs and their operand phrases in calculation order. Check the numeric
result and coverage of both passages separately. The validator rejects a
single passage containing both numeric operands in supported digit formats.
It cannot rule out paraphrases, alternate derivations or guessing. The 96 base
items with multi-paragraph evidence remain a separate descriptive category.

## Local evaluation runner

From the repository root in rag_llm, first generate the three locked datasets
as above. Run `python -m evaluation.run_benchmark` for a free offline smoke
test. This uses deterministic fake embeddings, real CPU FAISS, the existing
RetrievalQA chain and LangGraph, and scripted chat messages. No quality
scores are issued in smoke mode. Use --limit 3 or --engine rag / --engine agent
for a subset. Both engines run by default in the same fixed case order.

Only --live uses the configured embedding model and sends queries and retrieved
text to Gemini (may cost money). Supply both --input-rate and --output-rate
in USD per million tokens for a flat-rate estimate. Missing usage or rates
leave cost null. Provider billing, retries and tiered rates may differ.
Do not use independent test results for tuning.

The runner checks all three file hashes per set. It indexes one paper at a
time and reuses that index for both engines. Only inputs and document chunks
reach inference. No HTTP, upload, session database, web search or PDF parsing
is included. Each UTC run directory in evaluation/datasets/qasper/runs holds
config.json, predictions.jsonl and summary.json. Query latency excludes index
construction. Shared index time is repeated per engine, do not sum it twice.
Failures count separately and trigger a nonzero exit. Metrics use successful
eligible rows only. Always report n and failures alongside means.

Local metrics are not the official QASPER scorer. EM and token F1 take the
best eligible reference. Refusal is an English phrase heuristic. Exclude 28
disputed cases from quality scores. Evidence recall counts a passage when a
retrieved chunk overlaps it, accepting any candidate ID per evidence item.
Grounded F1 takes the best reference F1 gated on retrieving every evidence
item for that same reference. Neither metric verifies semantic entailment.
Report all three subsets separately. A smoke latency is not a model baseline.
