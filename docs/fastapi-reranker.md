# Local FastAPI reranking

Both RetrievalQA and LangGraph use the same retriever. The step 37 QASPER validation winner Mixed-32 (nDCG@5 0.4578) is registered locally as DocumentQA-CrossEncoder v5, alias candidate. Serving reads pinned local files independently of MLflow. Moving the alias alone does not change serving.

From the repository root with the project environment and cached MiniLM available, run

```powershell
$env:HF_HUB_OFFLINE='1'
$env:QA_RETRIEVAL='mixed-32'
& "$HOME\miniconda3\envs\rag_llm\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Provide the complete local model directories, including tokenizers. Defaults are `.tools/models/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (QA_BGE_PATH) and `evaluation/datasets/qasper/training/ablation-v1/mixed-32` (QA_RERANKER_PATH). The service checks SHA-256 of both model.safetensors files. Strict mixed-32 mode fails startup on missing files. Default auto mode falls back to legacy FAISS when weights are missing. To roll back set QA_RETRIEVAL to legacy and restart. QUERY_ENGINE selects the answer workflow separately.

Check GET /rag/retrieval/status for retrieval=mixed-32. With an active session and indexed document, POST /rag/retrieve with JSON

```json
{"session_id":"YOUR_SESSION","document_id":"YOUR_DOCUMENT","query":"What was the research budget?","top_k":5}
```

This returns evidence without generation. Page metadata depends on the original index. The relevance_logit is a ranking score, not a probability. Normal answer endpoints can still incur generation charges.

The first access rebuilds BM25 and BGE-small FAISS from stored chunks on CPU. Each process caches up to four indexes in memory. RRF (constant 60) supplies up to max(10, top_k) candidates to Mixed-32. The default response contains up to five passages. Allowed top_k is 1–20.

Run `python -m evaluation.smoke_qa_candidate` in rag_llm with the local assets to exercise a temporary PDF and database with real retrieval and simulated generation.
