# LangGraph-Based Agentic RAG System for Document Q&A

A document-aware conversational assistant built with **FastAPI, Streamlit, LangChain, LangGraph, Gemini, and FAISS**. A single Agent can choose tools, inspect their results, and make additional tool calls before answering.

The current application runs its API, PDF processing, file storage, and SQLite database locally. Gemini inference and Google Search require internet access and a valid Google API key. Earlier AWS components remain in the repository for reference; they are not needed for local startup.

## Features

- General conversation without uploading a document.
- PDF question answering with session-scoped FAISS retrieval.
- Context-dependent follow-ups and questions about saved conversation history.
- Optional Google Search and combined document/web answers.
- Assistant and Strict Document modes with different tool permissions.
- Resumable anonymous conversations with persisted answers and web sources.
- Multiple PDFs per conversation with a saved selection, per-document history and shared general/web turns.
- Tool execution records and retrieved document evidence displayed after each answer.
- Bounded execution with tool-call limits, a round limit, and a timeout.

## How the Agent works

**LangChain** provides the Gemini model integration, structured tool schemas, message types, text splitting, embeddings, and vector-store integration. **LangGraph** manages the model/tool execution loop and request-local state.

```mermaid
flowchart TD
    UI[Streamlit] --> API[FastAPI: validate session and current document]
    API --> Agent[Gemini decides the next action]
    Agent -->|Tool calls| Tools[Execute permitted tools]
    Tools --> Doc[Search current PDF]
    Tools --> History[Read saved conversation]
    Tools --> Web[Google Search]
    Doc --> Agent
    History --> Agent
    Web --> Agent
    Agent -->|Final answer| Save[Save answer and web sources in SQLite]
    Tools -->|Budget exhausted| Final[Final model call without tools]
    Final --> Save
    Save --> UI
```

The Agent is a **single tool-using Agent**, not a multi-agent platform. It cannot run shell commands, modify project files, or autonomously operate the computer.

| Tool | Purpose | Availability |
|---|---|---|
| `document_search(query)` | Retrieve evidence from the current PDF | A document must be attached |
| `conversation_history()` | Read server-provided history and resolve follow-ups | Both modes; Strict mode filters eligible history |
| `web_search(query)` | Obtain current information with Google grounding | Assistant mode with search enabled |

The backend binds the session and document IDs. Tool arguments cannot override those IDs or specify arbitrary file paths. Unknown or disallowed tool calls are rejected.

### Response modes

- **Assistant:** can use document evidence, history, general model knowledge, and optional web search.
- **Strict Document:** requires a PDF and only permits document retrieval and eligible document/history turns. The web tool is not exposed. If no evidence is obtained, the system returns an evidence-unavailable response.

With the Agent engine, response categories describe observed tool use rather than an initial routing decision. Assistant-mode document answers are conservatively labeled `HYBRID` because general explanation is allowed. This label alone does not mean web search occurred.

## Local setup

Python **3.12** was used to validate the current stack. Run commands from the repository root.

### 1. Prepare the environment

For a new checkout:

```bash
git clone https://github.com/Outlier622/Document-Q-A.git
cd Document-Q-A
conda create -n rag_llm python=3.12
conda activate rag_llm
python -m pip install -r requirements.txt
```

If `rag_llm` already exists, activate it and install the current requirements; do not recreate it.

### 2. Configure `.env`

Create `.env` in the project root with the following settings. Replace the API-key placeholder with your own key. Do not commit `.env`.

```dotenv
GOOGLE_API_KEY=your_google_api_key
LLM_MODEL=gemini-3.5-flash
HUGGINGFACE_EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
VECTOR_STORE_PATH=app/data/vectorstores/faiss_index
VECTOR_STORE_DIR=app/data/vectorstores

STORAGE_BACKEND=local
DOCUMENT_PROCESSING_MODE=sync
DATABASE_BACKEND=sqlite
SQLITE_DATABASE_PATH=app/data/app.db

QUERY_ENGINE=agent
AGENT_MAX_ROUNDS=4
AGENT_MAX_TOOL_CALLS=6
AGENT_TIMEOUT_SECONDS=180
AGENT_TOP_K=5
```

`LLM_MODEL` must be a model available to your Google account; the configured model above passed the live tool-loop smoke test. `VECTOR_STORE_PATH` is required for compatibility with the old shared-index endpoints. The main session-based UI builds a separate index for each uploaded PDF and does not require a prebuilt index at that default path.

### 3. Start the backend

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete` and check that no subsequent startup error appears.

### 4. Start the frontend in a second terminal

Activate the same environment and run:

```bash
python -m streamlit run frontend.py
```

- Frontend: [http://localhost:8501](http://localhost:8501)
- API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Keep both terminals running. The Agent runs inside the backend; it does not need a third process. No Docker, SQS worker, or PostgreSQL service is required in local mode.

If Streamlit reports a refused connection, check the backend terminal first, then use **Retry connection** or refresh the page. The frontend currently connects to `http://localhost:8000`.

## Try the Agent

1. Select Assistant and ask a general question without uploading a PDF.
2. Ask what your previous question was; inspect the `conversation_history` tool record.
3. Upload a PDF whose content you know and ask a factual question; inspect `document_search` and the retrieved evidence.
4. Ask a follow-up that refers to the previous answer.
5. Enable Google Search and ask the Agent to retrieve a claim from the PDF, then verify it against current external sources.
6. Switch to Strict Document and request web verification; no web tool should execute.

Expand **Tools used** after the answer. A `completed` tool status means execution succeeded, not that every generated statement is correct. Check retrieved evidence and source links against the answer.

## Storage and persistence

```text
app/data/app.db
app/data/sessions/{session_id}/
    pdfs/{document_id}.pdf
    texts/{document_id}.txt
    vectorstores/faiss_index_{document_id}/
        index.faiss
        index.pkl
```

PDF upload synchronously extracts text with pdfplumber, splits it, generates embeddings, and saves FAISS artifacts. Large uploads can take time. The embedding model may need downloading on its first use.

### Session PDF library

Choose one or more PDFs under **PDF library** and click **Upload and process**. Streamlit uploads files sequentially, keeping completed files if a subsequent upload fails. **Ask about** selects one PDF per question. The short ID distinguishes identical filenames. Refresh the library after background jobs finish. Cross-document search is outside this workflow.

- Repeat `POST /rag/upload-document-pdf` with the same session ID. Each ready PDF gets its own index and becomes the default on first attachment.
- `GET /rag/sessions/{session_id}/documents` lists ready documents and the current document_id.
- `POST /rag/sessions/{session_id}/documents/{document_id}/select` saves the default and returns the session with its scoped history.
- An explicit document_id in `/rag/retrieve`, `/rag/assistant/query` or `/rag/query-by-document` targets a member without switching the default. Omitting it uses the saved selection.

The server loads history for the requested PDF plus shared turns. Late replies stay with their original PDF. The session_documents table is created on startup. Legacy sessions retain their last attached PDF. Previously erased histories cannot be recovered from the old session pointer.

#### Compare and synthesize PDFs

With two or more ready PDFs, choose **Compare PDFs** or **Synthesize PDFs** under **Question scope**. Select 2–8 PDFs in the desired order. **Preview evidence** runs retrieval only. **Analyze PDFs** sends the question, selected excerpts, filenames and available page numbers to the configured Gemini model. It can incur API charges. These modes use neither web search nor single-document chat history. Results are request-scoped and do not change the selected PDF.

POST `/rag/library/query` with a body like

```json
{
  "session_id": "<active session>",
  "document_ids": ["<first PDF>", "<second PDF>"],
  "query": "Compare reported R&D spending for 2024, including the units.",
  "mode": "compare",
  "top_k": 10
}
```

Use mode `synthesize` for a unified account of agreements, contradictions and gaps. For the local preview, POST the same fields except mode to `/rag/library/retrieve`. top_k is the combined evidence budget (default 10, maximum 20, at least the number of documents).

Each PDF supplies its own BM25/BGE RRF candidate pool. Mixed-32 logits order the pooled results with one slot reserved per PDF. Legacy FAISS uses rank interleaving. D1E2 denotes the second ranked excerpt of the first selected PDF. Match citations to document_sources for IDs, filenames, metadata.page and original text. Page numbers may be absent for older indexes.

LangGraph requests structured findings and a conclusion. The server validates document coverage and citation membership. Missing findings suppress the conclusion. A valid citation ID alone does not verify semantic support, calculations or unit conversions. Inspect the excerpts before relying on the generated comparison.

#### Local question decomposition

Both library endpoints use the same deterministic planner. English and Chinese patterns split explicit clauses, pairs of years and common paired metrics. For example, "Compare revenue and profit in 2023 and 2024" produces four searches, one per metric and year. Unrecognized questions use one search. If more than four tasks are detected the fourth search uses the original question to retain context.

LangGraph plans, retrieves each task across the selected PDFs and requests one structured synthesis. The planner has no model calls. Multi-task retrieval interleaves documents and tasks, deduplicates chunks within each document and respects the combined top_k. Citation numbers identify the merged excerpts. The response plan maps each task to the retained citations. A match does not prove that the task was answered. A small budget may leave a task without excerpts. Preview the plan in Streamlit before generating an answer. Single-document chat is unchanged.

#### Query rewriting

The local Chinese/English rules handle polite openings, short year and metric substitutions and selected dependent clauses. For example, after "How much was 2023 revenue?", "What about 2024?" searches for "How much was 2024 revenue?". The local single-PDF rewrite uses prior questions scoped to the requested document, ignoring answer text and client-supplied history. Ambiguous year substitutions are left unchanged by the rules.

POST `/rag/retrieve` returns standalone_query for local inspection. LangGraph receives a search hint and can refine the search. The first successful PDF search is reported as standalone_query and each completed document_search records retrieval_query. Legacy RAG retains its model-based rewrite fallback with document-scoped history. Normal answer generation can incur provider charges.

Library preview and analysis both preserve the original plan query and expose retrieval_query per task. Only earlier clauses in this request supply context. Library mode has no access to single-document chat turns.

#### Adaptive retrieval

Mixed-32 checks each PDF search independently after reranking. A best logit of zero or below (low_score), or an explicit 1900-2099 year absent from positive-scoring top-k excerpts (missing_year), triggers one extra search if any chunks remain unseen. The initial depth is max(10, k). The retry doubles that depth and may simplify the wording or emphasize a missing year. Only unseen chunk IDs are rescored, using the original retrieval query. A stable top-k merge keeps the original order on ties. Legacy FAISS remains single-pass.

The retry limit applies per document and subquestion per tool call. Library decomposition can issue several searches. No extra generation call is required for this check. The zero threshold is a heuristic without calibration. Year matches can be incidental. A remaining warning is a reason to inspect evidence and does not automatically reject the answer.

Inspect adaptive on POST /rag/retrieve, agent_steps for document_search, or plan[].decisions by PDF label on the library endpoints. The trace records rounds, initial reasons, missing years, retry query when used, new candidate count and remaining warnings. In Streamlit, see Tools used or Retrieval plan.

#### Post-generation evidence checks

PDF retrieval answers expose verification with sentence-level claims, matched pages, unmatched quantities and review flags. RetrievalQA returns the same source documents used for generation. Library findings are checked against their own citations and the conclusion against its cited excerpts. Checks cover PDF text only. Web content and general knowledge are outside the scope.

text_match means literal text was located. calculation_checked covers explicit standalone addition or subtraction with supported operands and matching units. needs_review can include correct paraphrases or implicit calculations. This local heuristic cannot establish semantic entailment. Review labels are response-only.

#### Claim sources

Open **Claim sources** below a generated PDF answer. Each matched claim links to evidence in the current response under `verification.claims[].matches[]`. Document ID and filename identify the PDF, including duplicate filenames. The match includes chunk_id, page, an original extracted sentence (quote), paragraph references with section and paragraph_id, and the available citation or excerpt_id. Explicit arithmetic has separate matches by operand_index. Up to three distinct candidate spans are shown per literal claim or operand. A repeated amount alone cannot establish which mention was intended.

PDF page and paragraph numbers start at one. Pages count from the first physical PDF page. Paragraphs count extracted text blocks on that page, including headings. Character ranges are zero-based, end-exclusive offsets into the chunk or the normalized page text used for indexing, not PDF display coordinates. Use `quote` and `paragraphs[].quote` to inspect the original retrieved text. Literal matching normalizes whitespace, Unicode and case. A paraphrase is an approximate lexical match, not a direct quotation of the claim.

Legacy indexes lacking provenance fall back to page or excerpt precision. Rebuild the index from the PDF to populate paragraph metadata. Source details are response-only and are not restored from previous chat turns.

#### Insufficient evidence

PDF-only generation is checked locally before returning or saving an answer. Check abstained and verification.reasons. Missing evidence, uniformly nonpositive Mixed-32 scores, absent requested years, unsupported numbers, mismatched units, invalid citations and failed arithmetic can trigger abstention. A paraphrase may pass with a review warning when terms, polarity and quantities agree. These rules can miss contradictions and reject correct paraphrases.

A rejected single-PDF draft is replaced by a localized message. A library request may retain supported findings while withholding the conclusion. Inspect unsupported_documents and missing_documents. A single requested year must occur in each finding's cited evidence. For multi-year comparisons the conclusion's combined sources are checked for coverage. Invalid structured citations suppress the whole analysis.

Only the final message is saved by session chat. Library responses remain request-scoped. General chat and successful web-grounded answers are outside the PDF-only gate. The check runs after generation and cannot eliminate generation costs.

#### Local document management

In **PDF library**, open **Manage selected PDF**. The API base path below is `/rag/sessions/{session_id}/documents/{document_id}`. These operations use local storage and run synchronously. Only manage indexes produced by this application in a trusted local directory.

| Request relative to the document | Effect |
|---|---|
| GET `/index` | Check saved FAISS files, chunk count, size and PDF availability. Status is ready, missing or invalid. |
| POST `/reindex` | Regenerate text, layout cache and FAISS from the saved PDF. Keep the ID and history. |
| PUT at the base path | Send multipart `pdf_file`. Read the new document_id from the response. The previous ID, artifacts and linked history are retired on success. |
| DELETE at the base path | Remove the PDF, extracted text, layout cache, index and linked messages. Shared messages remain. |

The UI requires confirmation for replacement and deletion. If the selected document is deleted, the latest remaining attachment becomes selected. With no PDFs left, general chat remains available. Replacement of a nonselected document keeps the existing selection.

New indexes are built and reopened in staging before publication. File moves are reversed on ordinary transaction failures. The in-memory retrieval cache is invalidated on publication. Run one local API process for coordinated reads. The file lock is process-local and rollback does not cover abrupt process termination or power loss. Session IDs are anonymous access identifiers, so keep this development service private.

Tool steps and retrieved document excerpts are response-only: they are not restored after a restart. Graph state is not checkpointed. Keeping the same browser `client_id` allows the conversation to resume, but this anonymous identifier is not authentication.

## Main implementation files

| Location | Responsibility |
|---|---|
| `app/agents/graph.py` | LangGraph state, model/tool loop, limits, result metadata |
| `app/agents/tools.py` | Session-bound document, history, and web tools |
| `app/services/query_context_service.py` | Resolve server-owned query context |
| `app/services/document_retrieval_service.py` | Reusable current-document retrieval |
| `app/services/web_search_service.py` | Gemini grounding and source extraction |
| `app/services/rag_service.py` | Query entry point, answer persistence, retained legacy pipeline |
| `app/services/session_service.py` | Session, history, and document ownership checks |
| `app/processing/` | PDF extraction, splitting, embeddings, and FAISS |
| `app/routes/rag_route.py` | HTTP endpoints |
| `frontend.py` | Streamlit interface |

The preferred endpoint is `POST /rag/assistant/query`; `POST /rag/query-by-document` remains compatible. Session start/resume, session end, and PDF upload retain their existing endpoints. See the generated API documentation for request schemas.

## Dependencies and compatibility

The validated local stack includes LangChain **1.4.0**, LangGraph **1.2.11**, and `langchain-google-genai` **4.4.0**. Exact local pins are in `requirements.txt`.

The former Google integration 2.1.8 discarded thought signatures required by the configured Gemini model during multi-turn tool calls. The current integration preserves those messages. Retained RetrievalQA functionality uses `langchain-classic`; text splitting uses `langchain-text-splitters`.

Set `QUERY_ENGINE=legacy` and restart the backend to use the earlier classifier pipeline with the current local dependencies. This changes orchestration, not the local storage settings.

## Validation

Run offline tests with a disposable SQLite database and scripted models:

```bash
python -B -m unittest discover -s tests -v
python -m pip check
```

Opt-in live Gemini smoke test, using synthetic history rather than user documents:

```bash
python -B tests/live_agent_smoke.py
```

Live tests use API quota and may incur charges.

Validation performed during Agent integration:

- **25 offline tests passed**, covering tool loops, permission checks, failures, limits, timeouts, session context, persistence, and endpoint compatibility.
- Live Gemini model -> history tool -> model execution passed.
- A live Google Search check returned grounding sources.
- Dependency checks passed in `rag_llm`.
- The project owner subsequently reported successful manual UI functionality testing; this is not a formal benchmark.

The older `evaluation/` results cover an earlier three-category conversational pipeline, not the current Agent. They should not be presented as Agent accuracy results. Representative PDF end-to-end evaluation and a controlled Agent-versus-legacy comparison remain future work.

## Current limitations

- One active PDF per session; no multi-document library.
- No user authentication or production-scale load validation.
- Old indexes do not contain reliable page-level citations; retrieved excerpts are not sentence-level attribution.
- Final web sources come from search metadata; intermediate grounding spans are not presented as citations of the final synthesized answer.
- No token streaming, persistent Agent checkpoints, or interrupted-run recovery.
- A timed-out graph cannot forcibly stop a synchronous SDK operation already running in a worker thread, though that request cannot save a late answer.
- No autonomous file editing, command execution, or multi-agent collaboration.

## Infrastructure

For Terraform configuration and usage instructions, see:
[Terraform README](infra/terraform/README.md)

For local Kubernetes deployment and Kafka-based asynchronous PDF processing, see:
[Kubernetes and Kafka README](infra/kubernetes/README.md).

Kafka queues PDF ingestion for a background worker, with persisted job status,
bounded retries and a dead-letter topic. Kubernetes manifests run the API,
worker, Streamlit frontend and a local Kafka broker with persistent storage.
The default host setup remains synchronous; enable Kafka explicitly or use the
Kubernetes configuration. This is a single-instance local development setup,
with no AWS connection. Live container/cluster validation is still pending.

## Retained AWS implementation

A new [Terraform infrastructure draft](infra/terraform/README.md) describes S3,
SQS, ECS/Fargate, RDS PostgreSQL, IAM, ECR, logs and secret containers for a future
deployment. It is a local-only Infrastructure as Code exercise: no AWS account
connection, plan, apply or resource deployment was performed. It does not change
the current local application. Network IDs, a tested image and secret values
remain prerequisites for any future deployment.

The repository retains local/S3 storage abstractions, SQS worker code, PostgreSQL support, `Dockerfile.ecs`, and `requirements.ecs.txt`. These document the earlier deployment approach. The AWS dependency manifest has **not** been migrated to the current Agent stack and is not the supported installation path for this version.

Local runtime data and credentials should not be added to commits. Existing historical data tracked by Git is not automatically removed by this update.

## Further documentation

- [Agent configuration, response fields, and execution limits](docs/agent_setup.md)
- [Foundation interfaces and session scoping](docs/foundation_interfaces.md)
- [Earlier evaluation framework](evaluation/README.md)

Based on the original [Document-QA-RAG-System-FastAPI](https://github.com/FaisalAhmedBijoy/Document-QA-RAG-System-FastAPI) project.
