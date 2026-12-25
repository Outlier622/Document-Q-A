"""Local QA retrieval. Only call load_qa_store after resolving the trusted index path."""
from functools import lru_cache
from hashlib import sha256
import logging
import os
from pathlib import Path
from threading import RLock

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.services.hybrid_index import HybridIndex
from app.services.adaptive_retrieval import adaptive_search
from app.services.reranker import LocalCrossEncoder, rerank

ROOT = Path(__file__).resolve().parents[2]
BGE = ROOT / ".tools/models/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MIXED = ROOT / "evaluation/datasets/qasper/training/ablation-v1/mixed-32"
BGE_SHA = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
MIXED_SHA = "a53ca66eb15cc8f83a04e52c728c33597eb4cf260c45aee1f2ebea943966b313"
LOCK = RLock()
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _models():
    mode = os.getenv("QA_RETRIEVAL", "auto").strip().lower()
    if mode not in ("auto", "legacy", "mixed-32"):
        raise ValueError("QA_RETRIEVAL must be auto, legacy or mixed-32")
    if mode == "legacy":
        return None
    paths = (Path(os.getenv("QA_BGE_PATH", BGE)), Path(os.getenv("QA_RERANKER_PATH", MIXED)))
    for path, expected in zip(paths, (BGE_SHA, MIXED_SHA)):
        weights = path / "model.safetensors"
        if mode == "auto" and not weights.is_file():
            logger.warning("Candidate weights unavailable. Using legacy FAISS.")
            return None
        if sha256(weights.read_bytes()).hexdigest() != expected:
            raise ValueError("QA retrieval weight checksum mismatch")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(str(paths[0]), device="cpu", local_files_only=True)
    scorer = LocalCrossEncoder(paths[1])
    return encoder, scorer


def models():
    with LOCK:
        return _models()


def status():
    if models() is None:
        return {"retrieval": "legacy"}
    return dict(retrieval="mixed-32", encoder="BAAI/bge-small-en-v1.5", fusion="rrf",
                constant=60, depth=10, device="cpu", weights_sha256=MIXED_SHA)


class QAIndex(BaseRetriever):
    index: HybridIndex
    scorer: object
    k: int = 5

    def similarity_search(self, query, k=5):
        if type(k) is not int or not 1 <= k <= 20 or not query.strip():
            raise ValueError("Expected nonempty query and k between 1 and 20")
        ranked, trace = adaptive_search(self.index, self.scorer, query, k, rerank)
        return [doc.model_copy(update={"metadata": dict(doc.metadata, reranker="mixed-32",
                                                        adaptive=trace,
                                                        relevance_logit=value)})
                for doc, value in ranked]

    def _get_relevant_documents(self, query, *, run_manager):
        return self.similarity_search(query, k=self.k)


def source_chunks(store, default_id):
    """Recover source text, never use the legacy vectors for BGE queries."""
    chunks = []
    for i in range(store.index.ntotal):
        doc = store.docstore.search(store.index_to_docstore_id[i])
        if not isinstance(doc, Document):
            raise ValueError("Missing document in FAISS docstore")
        if not doc.page_content.strip():
            continue
        meta = dict(doc.metadata)
        meta.setdefault("document_id", default_id)
        meta.setdefault("chunk_id", f"{default_id}:legacy:{i}")
        chunks.append(Document(page_content=doc.page_content, metadata=meta))
    return chunks


@lru_cache(maxsize=4)
def _build(path, stamp):
    from app.processing.generate_vector_db import load_vector_store

    encoder, scorer = models()
    chunks = source_chunks(load_vector_store(str(path)), path.name)
    return QAIndex(index=HybridIndex(chunks, encoder, depth=10, rrf_constant=60), scorer=scorer)


def load_qa_store(path):
    if models() is None:
        from app.processing.generate_vector_db import load_vector_store
        return load_vector_store(str(path))
    path = Path(path).resolve()
    stamp = tuple((s.st_mtime_ns, s.st_size) for s in
                  ((path / "index.faiss").stat(), (path / "index.pkl").stat()))
    with LOCK:
        return _build(path, stamp)


def clear_cache():
    with LOCK:
        _build.cache_clear()
        _models.cache_clear()
