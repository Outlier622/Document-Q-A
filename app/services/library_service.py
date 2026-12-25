"""Local PDF lifecycle. Publish only verified indexes under the session lock."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import fitz
from fastapi import HTTPException
from sqlalchemy import delete, select

from app.processing.generate_text_chunks import generate_text_chunks_from_pdf
from app.processing.generate_vector_db import create_vector_store, load_vector_store
from app.services import qa_index
from app.services.document_processing_service import get_document_paths, storage_service
from app.services.session_service import (
    ACTIVE_JOB_STATUSES, MessageRecord, ProcessingJobRecord, SessionDocument, SessionLocal,
    _documents, _lock_session, _utc_now, get_active_session, has_document,
)


def paths(session_id, document_id):
    UUID(session_id)
    UUID(document_id)
    items = {k: Path(v) for k, v in get_document_paths(session_id, document_id).items()}
    items["stamp"] = Path(str(items["text"]) + ".sha256")
    base = Path("app/data/sessions").resolve() / session_id
    if base.is_symlink() or any(p.is_symlink() or not p.resolve().is_relative_to(base)
                                for p in items.values()):
        raise HTTPException(409, "Unexpected document storage path")
    return items


def _member(session_id, document_id):
    session = get_active_session(session_id)
    if session is None:
        raise HTTPException(409, "Inactive session")
    if not has_document(session, document_id):
        raise HTTPException(404, "Document not found in this session")
    if storage_service.is_s3:
        raise HTTPException(409, "Document management requires local storage")
    return next(d for d in session["documents"] if d["document_id"] == document_id)


def index_status(session_id, document_id):
    with qa_index.LOCK:
        doc = _member(session_id, document_id)
        files = paths(session_id, document_id)
        vector = files["vector"]
        artifacts = [vector / name for name in ("index.faiss", "index.pkl")]
        state, count = "missing", 0
        if all(p.is_file() for p in artifacts):
            try:
                store = load_vector_store(str(vector))
                count = store.index.ntotal
                state = "ready" if count and len(store.index_to_docstore_id) == count else "invalid"
            except Exception:
                state = "invalid"
        return {**doc, "status": state, "chunks": count, "pdf_available": files["pdf"].is_file(),
                "index_bytes": sum(p.stat().st_size for p in artifacts if p.is_file())}


def _build(source, staged, uid, filename):
    try:
        chunks = generate_text_chunks_from_pdf(str(source), str(staged["text"]),
                                               document_id=uid, source_name=filename)
    except (ValueError, RuntimeError, IndexError, fitz.FileDataError, fitz.EmptyFileError) as error:
        raise HTTPException(422, "Expected a readable PDF with extractable text") from error
    if not chunks:
        raise HTTPException(422, "No text to index")
    create_vector_store(chunks, str(staged["vector"]))
    store = load_vector_store(str(staged["vector"]))
    if store.index.ntotal != len(chunks) or len(store.index_to_docstore_id) != len(chunks):
        raise HTTPException(500, "Staged index verification failed")


def _publish(db, session, old_id, new_id, filename):
    docs = _documents(db, session)
    if not any(d["document_id"] == old_id for d in docs):
        raise HTTPException(404, "Document no longer available")
    sid = session.session_id
    if db.scalar(select(ProcessingJobRecord.job_id).where(
            ProcessingJobRecord.session_id == sid, ProcessingJobRecord.document_id == old_id,
            ProcessingJobRecord.status.in_(ACTIVE_JOB_STATUSES))):
        raise HTTPException(409, "Processing is still in progress")
    if new_id == old_id:
        return
    db.execute(delete(MessageRecord).where(MessageRecord.session_id == sid,
                                           MessageRecord.document_id == old_id))
    db.execute(delete(SessionDocument).where(SessionDocument.session_id == sid,
                                             SessionDocument.document_id == old_id))
    session.updated_at = _utc_now()
    if new_id:
        db.add(SessionDocument(session_id=sid, document_id=new_id,
                               uploaded_filename=filename, attached_at=session.updated_at))
    if session.document_id == old_id:
        remaining = [d for d in docs if d["document_id"] != old_id]
        if not new_id and remaining:
            new_id = remaining[-1]["document_id"]
            filename = remaining[-1]["uploaded_filename"]
        session.document_id = new_id
        session.uploaded_filename = filename if new_id else None


def manage(session_id, document_id, action, upload=None):
    doc = _member(session_id, document_id)
    old = paths(session_id, document_id)
    new_id = {"replace": str(uuid4()), "rebuild": document_id, "delete": None}[action]
    filename = doc["uploaded_filename"]
    base = old["pdf"].parent.parent
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp)
        staged = {}
        if new_id:
            target = paths(session_id, new_id)
            staged = {key: folder / p.name for key, p in target.items()}
            if upload is not None:
                filename = upload.filename or "uploaded.pdf"
                source = staged["pdf"]
                storage_service.save_uploaded_pdf(upload, str(source), session_id, new_id)
            else:
                staged.pop("pdf")
                source = old["pdf"]
                if not source.is_file():
                    raise HTTPException(409, "Original PDF missing. Replace the document instead.")
            _build(source, staged, new_id, filename)

        # Reverse the file moves if publication or the database commit fails.
        with qa_index.LOCK, ExitStack() as rollback:
            with SessionLocal.begin() as db:
                try:
                    session = _lock_session(db, session_id)
                except ValueError as error:
                    raise HTTPException(409, "Inactive session") from error
                _publish(db, session, document_id, new_id, filename)
                for key, path in old.items():
                    if action == "rebuild" and key == "pdf":
                        continue
                    if path.exists():
                        backup = folder / ("old-" + key)
                        path.rename(backup)
                        rollback.callback(backup.rename, path)
                for key, path in staged.items():
                    target[key].parent.mkdir(parents=True, exist_ok=True)
                    path.rename(target[key])
                    rollback.callback(target[key].rename, path)
                selected = session.document_id
            rollback.pop_all()
            qa_index._build.cache_clear()
    return {"action": action, "document_id": new_id, "selected_document_id": selected}
