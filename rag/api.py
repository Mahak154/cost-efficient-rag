"""FastAPI application for the low-cost LanceDB RAG service."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.config import EMBEDDING_DIMENSION, settings
from rag.ingest import ingest_path
from rag.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from rag.service import RAGService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
app = FastAPI(title="Cost-Efficient LanceDB RAG", version="1.0.0")
service = RAGService(settings)


class IngestRequest(BaseModel):
    path: str = Field(description="Absolute or project-relative folder/file path containing PDF, HTML, or Markdown.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        store="LanceDB (embedded/local)",
        embedding_model=settings.embedding_model,
        embedding_dimension=EMBEDDING_DIMENSION,
        table_row_count=service.table_row_count(),
        details={"db_uri": settings.db_uri, "table_name": settings.table_name},
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    path = Path(request.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Path does not exist: {request.path}")
    try:
        result = ingest_path(path, settings)
        return IngestResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    try:
        return QueryResponse(**service.ask(request.question, request.top_k, request.source_type))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # API boundary: retains diagnostic server log, avoids silent failure.
        logging.exception("Query failed")
        raise HTTPException(status_code=500, detail="Query processing failed; inspect service logs.") from exc
