import uvicorn
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.rag_route import router as rag_router
from app.services import qa_index
from app.services.rag_service import clear_default_chain


@asynccontextmanager
async def lifespan(app):
    logger.info("QA retrieval: %s", qa_index.status())
    try:
        yield
    finally:
        clear_default_chain()
        qa_index.clear_cache()

# Initialize FastAPI app
app = FastAPI(title="RAG API", lifespan=lifespan,
              description="API for querying Bangla and English using a RAG system", 
              version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Include the router
app.include_router(rag_router, prefix="/rag")

logger.info("Routers included successfully")

@app.get("/")
async def get_index():
    logger.info("Hello route triggered")
    return {"message": "Hello route triggered!"}


# Entry point for running the application
def run():
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


if __name__ == "__main__":
    run()
