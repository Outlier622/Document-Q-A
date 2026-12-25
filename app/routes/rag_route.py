import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config.configuration import Config
from app.core.logger import configure_logging
from app.schemas.rag_schema import (
    AssistantQuerySchema,
    EndSessionSchema,
    QueryOnlySchema,
    QueryWithReferenceSchema,
    StartOrResumeSessionSchema,
)
from app.agents.library import AnalysisRequest, analyze_library
from app.services.library_search import LibraryRequest
from app.services.decomposition import decompose, retrieve_plan
from app.services.query_rewrite import document_query
from app.services.library_service import index_status, manage
from app.services.rag_service import (
    enqueue_pdf_processing,
    generate_vector_store_for_pdf,
    query_assistant,
    query_rag_with_reference,
    query_rag_without_reference,
)
from app.services.session_service import (
    end_session,
    get_active_session,
    select_document,
    get_processing_job,
    is_session_active,
    start_or_resume_session,
)
from app.services.document_retrieval_service import retrieve_document
from app.services.qa_index import status as retrieval_status


router = APIRouter()
logger = configure_logging("RAG_ROUTE")
config = Config()


class RetrievalRequest(BaseModel):
    session_id: str
    document_id: str | None = None
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20, strict=True)


@router.post("/library/retrieve")
def retrieve_library(request: LibraryRequest):
    return retrieve_plan(request, decompose(request.query))


@router.post("/library/query")
async def query_library(request: AnalysisRequest):
    return await analyze_library(request, config.AGENT_TIMEOUT_SECONDS)


@router.get("/retrieval/status")
def retrieval_info():
    return retrieval_status()


@router.post("/retrieve")
def retrieve(request: RetrievalRequest):
    """Inspect session-scoped evidence without calling a generation model."""
    if not request.query.strip():
        raise HTTPException(400, "Query cannot be empty")
    session = get_active_session(request.session_id, request.document_id)
    if not session:
        raise HTTPException(409, "Inactive session")
    uid = session["document_id"] if request.document_id is None else request.document_id
    query = document_query(request.query, session["chat_history"], uid)
    try:
        excerpts = retrieve_document(request.session_id, query, request.top_k, uid)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Document not available for this session") from exc
    decision = excerpts[0]["metadata"].get("adaptive") if excerpts else None
    return {**retrieval_status(), "standalone_query": query, "excerpts": excerpts,
            "adaptive": decision}


@router.get("/")
async def get_index():
    return {"message": "Welcome to the document-aware assistant API!"}


@router.post("/query")
async def query_rag(request: QueryOnlySchema):
    return await query_rag_without_reference(request)


@router.post("/query-with-reference")
async def query_rag_reference(request: QueryWithReferenceSchema):
    return await query_rag_with_reference(request)


@router.post("/sessions/start-or-resume")
async def start_or_resume_anonymous_session(
    request: StartOrResumeSessionSchema,
):
    try:
        session_data = start_or_resume_session(request.client_id)
        return JSONResponse(content=session_data)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@router.get("/sessions/{session_id}/documents")
def list_documents(session_id: str):
    session = get_active_session(session_id)
    if not session:
        raise HTTPException(409, "Active session not found")
    return {"document_id": session["document_id"], "documents": session["documents"]}


@router.post("/sessions/{session_id}/documents/{document_id}/select")
def choose_document(session_id: str, document_id: str):
    try:
        return select_document(session_id, document_id)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


DOCUMENT_PATH = "/sessions/{session_id}/documents/{document_id}"


@router.get(DOCUMENT_PATH + "/index")
def document_index(session_id: str, document_id: str):
    return index_status(session_id, document_id)


@router.post(DOCUMENT_PATH + "/reindex")
def rebuild_document(session_id: str, document_id: str):
    return manage(session_id, document_id, "rebuild")


@router.put(DOCUMENT_PATH)
def replace_document(session_id: str, document_id: str, pdf_file: UploadFile = File(...)):
    return manage(session_id, document_id, "replace", pdf_file)


@router.delete(DOCUMENT_PATH)
def delete_document(session_id: str, document_id: str):
    return manage(session_id, document_id, "delete")


@router.post("/sessions/{session_id}/end")
async def end_anonymous_session(
    session_id: str,
    request: EndSessionSchema,
):
    try:
        result = end_session(
            client_id=request.client_id,
            session_id=session_id,
        )
        return JSONResponse(content=result)

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error


@router.post("/upload-document-pdf")
async def upload_pdf(
    pdf_file: UploadFile = File(...),
    session_id: str = Form(...),
):
    if not is_session_active(session_id):
        raise HTTPException(
            status_code=409,
            detail="The conversation has ended or does not exist.",
        )

    document_id = str(uuid.uuid4())
    session_base_path = f"app/data/sessions/{session_id}"

    saved_pdf_path = f"{session_base_path}/pdfs/{document_id}.pdf"
    output_text_file_path = f"{session_base_path}/texts/{document_id}.txt"
    saved_vector_store_path = (
        f"{session_base_path}/vectorstores/faiss_index_{document_id}"
    )

    logger.info(
        f"Uploading PDF. session_id={session_id}, "
        f"document_id={document_id}, "
        f"vector_store_path={saved_vector_store_path}"
    )

    if config.DOCUMENT_PROCESSING_MODE in {"sqs", "kafka"}:
        job_id = str(uuid.uuid4())
        return await enqueue_pdf_processing(
            pdf_file=pdf_file,
            session_id=session_id,
            document_id=document_id,
            job_id=job_id,
            saved_pdf_path=saved_pdf_path,
        )

    return await generate_vector_store_for_pdf(
        pdf_file=pdf_file,
        session_id=session_id,
        document_id=document_id,
        saved_pdf_path=saved_pdf_path,
        output_text_file_path=output_text_file_path,
        saved_vector_store_path=saved_vector_store_path,
    )


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = get_processing_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found.")
    return JSONResponse(content=job)


@router.post("/assistant/query")
async def assistant_query(request: AssistantQuerySchema):
    logger.info(
        f"Assistant query received. session_id={request.session_id}, "
        f"document_id={request.document_id}, "
        f"assistant_mode={request.assistant_mode}, "
        f"web_search_enabled={request.web_search_enabled}, "
        f"query={request.query}, "
        f"chat_history_length={len(request.chat_history)}"
    )
    return await query_assistant(request)


# Keep the original endpoint working for existing clients and evaluation scripts.
@router.post("/query-by-document")
async def query_by_document(request: AssistantQuerySchema):
    return await assistant_query(request)
