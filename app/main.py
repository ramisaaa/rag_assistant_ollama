"""
FastAPI entrypoint.

Endpoints:
  POST /ingest       — load documents into the vectorstore
  POST /ask          — ask a question, get an answer with citations
  GET  /retrieve     — raw semantic search (useful for debugging)
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.chain import answer
from app.rag import ingest_documents, retrieve

app = FastAPI(
    title="RAG Conversational Assistant",
    description="Ask questions over your document corpus using RAG.",
    version="1.0.0",
)


# ---------- Schemas ----------

class IngestRequest(BaseModel):
    docs_path: str | None = Field(
        default=None,
        description="Optional path override. Defaults to DOCS_PATH in .env.",
    )

class IngestResponse(BaseModel):
    chunks_stored: int
    message: str

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Your question.")
    k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve.")

class Citation(BaseModel):
    source: str
    page: int | None

class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    chunks_used: int

class RetrieveRequest(BaseModel):
    query: str
    k: int = Field(default=4, ge=1, le=10)


# ---------- Endpoints ----------

@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    """Ingest documents from the configured folder into the vectorstore."""
    try:
        n = ingest_documents(req.docs_path)
        return IngestResponse(chunks_stored=n, message=f"Successfully stored {n} chunks.")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Ask a question. Returns LLM answer with citations."""
    try:
        result = answer(req.question, k=req.k)
        return AskResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrieve")
def search(req: RetrieveRequest):
    """Raw semantic search — returns chunks without LLM generation."""
    try:
        chunks = retrieve(req.query, k=req.k)
        return {"query": req.query, "results": chunks}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
