"""Single-document in-memory adapters for the project's actual QA chains."""
import re
from time import perf_counter

from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.agents.graph import run_agent
from app.config.configuration import Config
from app.processing.generate_embeddings import get_embeddings
from app.processing.generate_rag_chain import create_rag_chain, initialize_llm
from app.schemas.rag_schema import AssistantQuerySchema
from app.services.document_retrieval_service import retrieve_chunks


class ScriptedChat(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def index_document(doc, config, embeddings):
    spans, parts, offset = [], [], 0
    for p in doc.passages:
        text = re.sub(r"\s+", " ", p.text).strip()
        if not text:
            continue
        spans.append((offset, offset + len(text), p.passage_id))
        parts.append(text)
        offset += len(text) + 1
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "।", " ", ""], add_start_index=True)
    source = " ".join(parts)
    chunks = splitter.split_documents([Document(page_content=source)])
    for chunk in chunks:
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content)
        if start < 0 or source[start:end] != chunk.page_content:
            raise ValueError("Invalid chunk offset")
        chunk.metadata["passages"] = [pid for a, b, pid in spans if a < end and b > start]
    return FAISS.from_documents(chunks, embeddings)


class Engines:
    def __init__(self, live):
        self.live = live
        self.config = Config()
        self.embeddings = get_embeddings() if live else DeterministicFakeEmbedding(size=16)
        self.llm = initialize_llm() if live else None

    def index(self, doc):
        return index_document(doc, self.config, self.embeddings)

    async def ask(self, engine, store, doc_id, query):
        model = self.llm
        if not self.live:
            messages = [AIMessage(content="Offline fixture response")]
            if engine == "agent":
                messages.insert(0, AIMessage(content="", tool_calls=[
                    dict(name="document_search", args={"query": query}, id="search")]))
            model = ScriptedChat(responses=messages)
        started = perf_counter()
        steps = []
        limit_reached = False
        with get_usage_metadata_callback() as usage:
            if engine == "rag":
                chain = create_rag_chain(store, llm=model)
                chain.return_source_documents = True
                result = await chain.ainvoke({"query": query})
                answer = result["result"]
                metadata = [d.metadata for d in result["source_documents"]]
            else:
                request = AssistantQuerySchema(session_id="benchmark", document_id=doc_id,
                                               query=query, assistant_mode="strict",
                                               web_search_enabled=False)

                def retrieve(session_id, query, top_k, document_id):
                    if session_id != request.session_id or document_id != doc_id:
                        raise ValueError("Document mismatch")
                    return retrieve_chunks(store, query, top_k)

                result = await run_agent(request, self.config, model=model, retriever=retrieve)
                steps = result["agent_steps"]
                limit_reached = result["agent_limit_reached"]
                answer = result["answer"]
                metadata = [d["metadata"] for d in result["document_sources"]]
                if not self.live and not metadata:
                    raise RuntimeError("Scripted document search failed")
        if not answer.strip():
            raise ValueError("Empty answer")
        stats = list(usage.usage_metadata.values())
        return dict(answer=answer, steps=steps, chunks=metadata, limit_reached=limit_reached,
                    latency_ms=(perf_counter()-started)*1000,
                    input_tokens=sum(m["input_tokens"] for m in stats) if stats else None,
                    output_tokens=sum(m["output_tokens"] for m in stats) if stats else None)
