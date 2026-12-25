"""Local FastAPI integration check. Real PDF and retrieval, no remote LLM calls."""
import os
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import fitz
from fastapi.testclient import TestClient
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.messages import AIMessage, ToolMessage

QUERY = "How much did Orion spend on research and development in 2024?"
ANSWER = "Orion spent 42 million dollars on research and development in 2024."


def pdf(answer=ANSWER):
    with fitz.open() as doc:
        for page in range(1, 13):
            text = answer if page == 7 else f"Orion division {page} published its inventory report."
            doc.new_page().insert_textbox((70, 80, 500, 400), text)
        return doc.tobytes()


class LocalAgent:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            assert "42 million" in messages[-1].content
            return AIMessage(content=ANSWER)
        return AIMessage(content="", tool_calls=[dict(name="document_search",
                                                       args={"query": QUERY}, id="doc")])


def run(tmp):
    os.environ.update(DATABASE_BACKEND="sqlite", SQLITE_DATABASE_PATH=str(tmp/"qa.db"),
                      DOCUMENT_PROCESSING_MODE="sync", STORAGE_BACKEND="local",
                      HF_HUB_OFFLINE="1", QA_RETRIEVAL="mixed-32", QUERY_ENGINE="agent",
                      GOOGLE_API_KEY="offline-placeholder", LLM_MODEL="unused",
                      HUGGINGFACE_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
                      VECTOR_STORE_PATH=str(tmp/"default"), CHUNK_SIZE="1000", CHUNK_OVERLAP="0")
    from app.main import app
    from app.services import qa_index, rag_service
    from app.database.database import engine

    def start(client):
        result = client.post("/rag/sessions/start-or-resume", json={"client_id": str(uuid4())})
        result.raise_for_status()
        return result.json()["session_id"]

    with TestClient(app) as client:
        assert client.get("/rag/retrieval/status").json()["retrieval"] == "mixed-32"
        session = start(client)
        upload = client.post("/rag/upload-document-pdf", data={"session_id": session},
                             files={"pdf_file": ("orion.pdf", pdf(), "application/pdf")})
        upload.raise_for_status()
        uid = upload.json()["document_id"]
        other = client.post("/rag/upload-document-pdf", data={"session_id": session},
                            files={"pdf_file": ("orion.pdf", pdf(ANSWER.replace("42", "99")),
                                                "application/pdf")})
        other.raise_for_status()
        second = other.json()["document_id"]
        catalog = f"/rag/sessions/{session}/documents"
        docs = client.get(catalog).json()
        assert {d["document_id"] for d in docs["documents"]} == {uid, second}
        assert docs["document_id"] == second
        default = client.post("/rag/retrieve", json=dict(session_id=session, query=QUERY))
        assert "99 million" in default.json()["excerpts"][0]["text"]
        foreign = f"/rag/sessions/{start(client)}/documents/{uid}/select"
        assert client.post(foreign).status_code == 404
        scope = dict(session_id=session, document_ids=[uid, second], query=QUERY, top_k=2)
        evidence = client.post("/rag/library/retrieve", json=scope)
        evidence.raise_for_status()
        assert evidence.json()["ranking"] == "mixed-32"
        refs = {c["citation"]: c for c in evidence.json()["document_sources"]}
        assert "42 million" in refs["D1E1"]["text"] and "99 million" in refs["D2E1"]["text"]
        assert all(c["metadata"]["page"] == 7 for c in refs.values())

        from unittest.mock import AsyncMock
        from app.agents.library import Analysis, Finding

        async def respond(messages):
            assert "42 million" in messages[-1].content and "99 million" in messages[-1].content
            import json
            hits = json.loads(messages[-1].content)["excerpts"]
            refs = [next(h["citation"] for h in hits if value in h["text"])
                    for value in ("42 million", "99 million")]
            return Analysis(findings=[
                Finding(document="D1", finding="42 million", citations=[refs[0]]),
                Finding(document="D2", finding="99 million", citations=[refs[1]])],
                conclusion="99 million - 42 million = 57 million", citations=refs)

        with patch("app.agents.library.initialize_llm") as init:
            unauthorized = dict(scope, document_ids=[uid, str(uuid4())])
            assert client.post("/rag/library/query", json=unauthorized).status_code == 404
            init.assert_not_called()
            init.return_value.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=respond)
            for mode in ("compare", "synthesize"):
                response = client.post("/rag/library/query", json=dict(scope, mode=mode))
                response.raise_for_status()
                assert "57 million" in response.json()["answer"]
                report = response.json()["verification"]
                assert report["status"] == "calculation_checked" and not response.json()["abstained"]
                assert response.json()["citations"] == ["D1E1", "D2E1"]
                operands = report["claims"][-1]["matches"]
                assert [m["document_id"] for m in operands] == [second, uid]
                assert all(m["page"] == 7 and m["paragraphs"][0]["paragraph"] == 1
                           and m["filename"] == "orion.pdf" for m in operands)
                print("Same-name operand citations OK", mode, flush=True)
            complex_body = dict(scope, query=QUERY + " What inventory reports were published?", top_k=6)
            preview = client.post("/rag/library/retrieve", json=complex_body)
            preview.raise_for_status()
            plan = preview.json()["plan"]
            assert len(plan) == 2 and all(t["excerpts"] for t in plan)
            complex_result = client.post("/rag/library/query", json=complex_body)
            complex_result.raise_for_status()
            assert complex_result.json()["plan"] == plan
            async def wrong(messages):
                draft = await respond(messages)
                draft.conclusion = "99 million - 42 million = 888 million"
                return draft

            init.return_value.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=wrong)
            blocked = client.post("/rag/library/query", json=scope)
            blocked.raise_for_status()
            assert blocked.json()["abstained"] and "888 million" not in blocked.text
            assert len(blocked.json()["findings"]) == 2 and not blocked.json()["citations"]
            print("Decomposition and evidence mapping OK", plan, flush=True)
        assert client.get(catalog).json()["document_id"] == second
        print("Cross-document ranking, comparison, synthesis and scope OK", flush=True)
        body = dict(session_id=session, document_id=uid, query=QUERY)
        assert client.post("/rag/retrieve", json=dict(body, session_id=start(client))).status_code == 404
        result = client.post("/rag/retrieve", json=body)
        result.raise_for_status()
        assert result.json()["adaptive"]["rounds"] == 1
        chunks = result.json()["excerpts"]
        assert len(chunks) == 5 and "42 million" in chunks[0]["text"]
        assert chunks[0]["metadata"]["page"] == 7
        assert all(c["metadata"]["document_id"] == uid and c["metadata"]["reranker"] == "mixed-32"
                   for c in chunks)
        scores = [c["metadata"]["relevance_logit"] for c in chunks]
        assert scores == sorted(scores, reverse=True)
        print("Mixed-32 page", chunks[0]["metadata"]["page"], "scores", scores, flush=True)
        body.update(assistant_mode="strict", web_search_enabled=False)
        with patch("app.agents.graph.initialize_llm", return_value=LocalAgent()):
            result = client.post("/rag/assistant/query", json=body)
            result.raise_for_status()
            answer = result.json()
            assert answer["execution_engine"] == "langgraph" and answer["answer"] == ANSWER
            assert answer["document_sources"][0]["metadata"]["page"] == 7
            assert answer["agent_steps"][0]["adaptive"]["rounds"] == 1
            assert answer["verification"]["status"] == "text_match"
            match = answer["verification"]["claims"][0]["matches"][0]
            assert match["page"] == 7 and match["quote"] == ANSWER
            assert match["paragraphs"][0]["paragraph_id"] == f"{uid}:p7:b1"
            assert match["page_start"] == 0 and match["page_end"] == len(ANSWER)
            follow = dict(body, query="What about 2025?")
            preview = client.post("/rag/retrieve", json=follow).json()
            assert preview["standalone_query"] == QUERY.replace("2024", "2025")
            trace = preview["adaptive"]
            assert trace["rounds"] == 2 and trace["new_candidates"] == 2
            assert "missing_year" in trace["remaining"]
            print("Adaptive follow-up", trace, flush=True)
            other = client.post("/rag/retrieve", json=dict(follow, document_id=second)).json()
            assert other["standalone_query"] == follow["query"]
            tasks = dict(scope, query="Orion research spending in 2024; What about 2025?")
            plan = client.post("/rag/library/retrieve", json=tasks).json()["plan"]
            assert plan[1]["retrieval_query"] == "Orion research spending in 2025"
            assert all(d["rounds"] == 2 for d in plan[1]["decisions"].values())
            assert len(plan[1]["decisions"]) == 2
            print("Local rewrite, cross-PDF isolation and library preview OK", flush=True)
        with patch.object(rag_service.config, "QUERY_ENGINE", "legacy"), \
                patch.object(rag_service, "classify_query", return_value="DOCUMENT"), \
                patch("app.processing.generate_rag_chain.initialize_llm",
                      return_value=FakeListLLM(responses=[ANSWER])), \
                patch.object(qa_index, "rerank", wraps=qa_index.rerank) as spy:
            result = client.post("/rag/query-by-document", json=body)
            result.raise_for_status()
            assert result.json()["answer"] == ANSWER
            assert result.json()["verification"]["status"] == "text_match"
            assert len(spy.call_args.args[1]) == 10 and spy.call_args.args[3] == 5
        assert qa_index._build.cache_info().hits >= 2
        with patch.object(rag_service.config, "VECTOR_STORE_PATH",
                          f"app/data/sessions/{session}/vectorstores/faiss_index_{uid}"), \
                patch("app.processing.generate_rag_chain.initialize_llm",
                      return_value=FakeListLLM(responses=[ANSWER])), \
                patch.object(qa_index, "rerank", wraps=qa_index.rerank) as spy:
            result = client.post("/rag/query", json={"query": QUERY})
            result.raise_for_status()
            assert result.json()["answer"] == ANSWER and spy.call_count == 1
            result = client.post("/rag/query-with-reference",
                                 json={"query": QUERY, "expected_answer": ANSWER})
            result.raise_for_status()
            assert "42 million" in result.json()["context"][0]
            assert result.json()["verification"]["status"] == "text_match"
            assert spy.call_count == 2
            print("Agent, library, RAG and reference verification OK", flush=True)
        assert client.get(catalog).json()["document_id"] == second
        selected = client.post(f"{catalog}/{uid}/select").json()
        assert selected["document_id"] == uid and len(selected["chat_history"]) == 2
        with patch("app.agents.graph.initialize_llm", return_value=LocalAgent()):
            denied = client.post("/rag/assistant/query", json=follow)
            denied.raise_for_status()
            assert denied.json()["abstained"] and "missing_year" in denied.json()["verification"]["reasons"]
            assert ANSWER not in denied.json()["answer"] and not denied.json()["verification"]["claims"]
            last = client.post(f"{catalog}/{uid}/select").json()["chat_history"][-1]
            assert last["answer"] == denied.json()["answer"] and last["source_type"] == "insufficient_evidence"
        print("Abstention: missing year, arithmetic and saved history OK", flush=True)
        assert client.post(f"{catalog}/{second}/select").json()["chat_history"] == []
        print("Two same-name PDFs, selection, isolated answers and history OK", flush=True)
        print("Agent, RetrievalQA, cache and isolation OK", flush=True)
    os.environ["QA_RETRIEVAL"] = "legacy"
    with TestClient(app) as client:
        result = client.post("/rag/retrieve", json=dict(session_id=session, document_id=uid, query=QUERY))
        result.raise_for_status()
        assert result.json()["retrieval"] == "legacy" and len(result.json()["excerpts"]) == 5
        print("Legacy fallback OK")
    os.environ["QA_RETRIEVAL"] = "mixed-32"
    with TestClient(app) as client:
        from app.services.library_service import paths
        url = f"{catalog}/{uid}"
        old = paths(session, uid)
        assert client.get(url + "/index").json()["chunks"] == 12
        for method, suffix in (("get", "/index"), ("post", "/reindex"), ("delete", "")):
            assert getattr(client, method)(foreign.removesuffix("/select") + suffix).status_code == 404
        bad = {"pdf_file": ("bad.pdf", b"bad", "application/pdf")}
        assert client.put(foreign.removesuffix("/select"), files=bad).status_code == 404
        assert client.put(url, files=bad).status_code == 422
        assert client.post("/rag/retrieve", json=body).json()["excerpts"][0]["metadata"]["page"] == 7
        (old["vector"] / "index.faiss").unlink()
        assert client.get(url + "/index").json()["status"] == "missing"
        assert client.post(url + "/reindex").json()["document_id"] == uid
        assert client.get(url + "/index").json()["status"] == "ready"
        assert len(client.post(url + "/select").json()["chat_history"]) == 3
        files = {"pdf_file": ("updated.pdf", pdf(ANSWER.replace("42", "75")), "application/pdf")}
        updated = client.put(url, files=files)
        updated.raise_for_status()
        fresh = updated.json()["document_id"]
        assert fresh != uid and not any(p.exists() for p in old.values())
        assert client.post("/rag/retrieve", json=body).status_code == 404
        assert client.post(f"{catalog}/{fresh}/select").json()["chat_history"] == []
        query = dict(session_id=session, query=QUERY)
        hit = client.post("/rag/retrieve", json=query).json()["excerpts"][0]
        assert "75 million" in hit["text"] and hit["metadata"]["document_id"] == fresh
        assert client.delete(f"{catalog}/{fresh}").json()["selected_document_id"] == second
        assert not any(p.exists() for p in paths(session, fresh).values())
        assert "99 million" in client.post("/rag/retrieve", json=query).json()["excerpts"][0]["text"]
        assert client.delete(f"{catalog}/{second}").json()["selected_document_id"] is None
        assert client.get(catalog).json()["documents"] == []
        print("Replacement, failure isolation, rebuild, delete and fallback OK")
    engine.dispose()


if __name__ == "__main__":
    from contextlib import chdir

    with TemporaryDirectory() as folder, chdir(folder):
        try:
            run(Path(folder))
        finally:
            logging.shutdown()
