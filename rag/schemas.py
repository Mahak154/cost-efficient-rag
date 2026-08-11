"""Pydantic contracts for the RAG HTTP API."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=20)
    source_type: str | None = Field(
        default=None,
        description="Optional metadata filter. Allowed values: pdf, html, md.",
    )


class Citation(BaseModel):
    chunk_id: str
    source: str
    page: int | None = None
    chunk_index: int
    score: float
    excerpt: str


class QueryMetrics(BaseModel):
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    retrieved_chunk_count: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    generator_model: str | None = None


class QueryResponse(BaseModel):
    answer: str
    no_relevant_context: bool
    citations: list[Citation]
    metrics: QueryMetrics


class IngestResponse(BaseModel):
    files_seen: int
    chunks_prepared: int
    rows_inserted: int
    rows_updated: int
    table_row_count: int
    embedding_model: str
    embedding_dimension: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int


class HealthResponse(BaseModel):
    status: str
    store: str
    embedding_model: str
    embedding_dimension: int
    table_row_count: int
    details: dict[str, Any] = {}
