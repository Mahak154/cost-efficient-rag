"""Environment-driven configuration for the cost-efficient RAG service."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    return default if value is None else float(value)


@dataclass(frozen=True)
class Settings:
    """Runtime settings. No credentials are embedded in source code."""

    db_uri: str = os.getenv("RAG_DB_URI", "./data/lancedb")
    table_name: str = os.getenv("RAG_TABLE_NAME", "chunks")
    embedding_model: str = os.getenv(
        "RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    generator_model: str = os.getenv("RAG_GENERATOR_MODEL", "gpt-5-mini")
    judge_model: str = os.getenv("RAG_JUDGE_MODEL", "gpt-5-mini")
    chunk_size_tokens: int = _int_env("RAG_CHUNK_SIZE_TOKENS", 180)
    chunk_overlap_tokens: int = _int_env("RAG_CHUNK_OVERLAP_TOKENS", 30)
    default_top_k: int = _int_env("RAG_DEFAULT_TOP_K", 5)
    relevance_threshold: float = _float_env("RAG_RELEVANCE_THRESHOLD", 0.35)
    log_path: str = os.getenv("RAG_LOG_PATH", "./logs/query_metrics.jsonl")

    @property
    def db_path(self) -> Path:
        return Path(self.db_uri)

    @property
    def log_file(self) -> Path:
        return Path(self.log_path)


settings = Settings()

# The local encoder below is known to emit 384-dimensional vectors. The service
# verifies the dimension at ingest time and persists it in every record.
EMBEDDING_DIMENSION = 384
