"""Search an explicitly authorized collection without changing the active PDF."""
from math import isfinite

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.services.document_retrieval_service import retrieve_document
from app.services.session_service import get_active_session


class LibraryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(min_length=1)
    document_ids: list[str] = Field(min_length=2, max_length=8)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=10, ge=2, le=20, strict=True)

    @model_validator(mode="after")
    def validate_scope(self):
        if len(set(self.document_ids)) != len(self.document_ids) or not all(self.document_ids):
            raise ValueError("Choose distinct documents")
        if self.top_k < len(self.document_ids):
            raise ValueError("Reserve at least one excerpt per document")
        return self


def check_scope(request):
    session = get_active_session(request.session_id)
    if session is None:
        raise HTTPException(409, "Inactive session")
    names = {d["document_id"]: d["uploaded_filename"] for d in session["documents"]}
    if not set(request.document_ids) <= names.keys():
        raise HTTPException(404, "Document not found in this session")
    return names


def search_library(request):
    names = check_scope(request)
    candidates = []
    decisions = {}
    for i, uid in enumerate(request.document_ids, 1):
        try:
            hits = retrieve_document(request.session_id, request.query, max(10, request.top_k),
                                     document_id=uid)
        except FileNotFoundError as exc:
            raise HTTPException(409, "Document index unavailable. Refresh or rebuild it.") from exc
        if not hits:
            raise HTTPException(409, "One selected document has no searchable text")
        if decision := hits[0]["metadata"].get("adaptive"):
            decisions[f"D{i}"] = decision
        for rank, hit in enumerate(hits, 1):
            meta = dict(hit["metadata"], document_id=uid)
            candidates.append(dict(document_id=uid, filename=names[uid], label=f"D{i}",
                                   citation=f"D{i}E{rank}", rank=rank,
                                   text=hit["text"], metadata=meta))
    # Each QAIndex scores the same query against its RRF pool with the same
    # cross-encoder. Compare raw logits across pools, never per-PDF RRF scores.
    mixed = all(c["metadata"].get("reranker") == "mixed-32" and
                isfinite(c["metadata"].get("relevance_logit", float("nan"))) for c in candidates)
    if mixed:
        candidates.sort(key=lambda c: -c["metadata"]["relevance_logit"])
    else:
        candidates.sort(key=lambda c: c["rank"])
    remaining = request.top_k - len(request.document_ids)
    selected = []
    for c in candidates:
        if c["rank"] == 1 or remaining:
            selected.append(c)
            if c["rank"] > 1:
                remaining -= 1
    check_scope(request)
    return dict(ranking="mixed-32" if mixed else "round-robin", document_sources=selected,
                decisions=decisions)
