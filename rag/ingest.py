"""Corpus ingestion for PDF, HTML, and Markdown with deterministic, idempotent IDs."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import lancedb
import numpy as np
import tiktoken
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from rag.config import EMBEDDING_DIMENSION, Settings

SUPPORTED_SUFFIXES = {".pdf": "pdf", ".html": "html", ".htm": "html", ".md": "md"}


@dataclass(frozen=True)
class SourceDocument:
    path: Path
    source_type: str
    title: str
    pages: list[tuple[int | None, str]]
    document_sha256: str


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sha256(value: bytes | str) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _read_pdf(path: Path) -> list[tuple[int | None, str]]:
    reader = PdfReader(str(path))
    return [(page_no, _normalise(page.extract_text() or "")) for page_no, page in enumerate(reader.pages, 1)]


def _read_html(path: Path) -> tuple[str, list[tuple[int | None, str]]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = _normalise(soup.title.get_text(" ", strip=True)) if soup.title else path.stem
    return title or path.stem, [(None, _normalise(soup.get_text(" ", strip=True)))]


def _read_markdown(path: Path) -> tuple[str, list[tuple[int | None, str]]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    title = match.group(1).strip() if match else path.stem
    # Keep heading wording, while removing Markdown decoration that harms embedding quality.
    text = re.sub(r"(^|\n)#{1,6}\s*", r"\1", raw)
    text = re.sub(r"[`*_]{1,3}", "", text)
    return title, [(None, _normalise(text))]


def load_document(path: Path) -> SourceDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path}")
    source_type = SUPPORTED_SUFFIXES[suffix]
    raw_sha = _sha256(path.read_bytes())
    if source_type == "pdf":
        pages = _read_pdf(path)
        title = path.stem
    elif source_type == "html":
        title, pages = _read_html(path)
    else:
        title, pages = _read_markdown(path)
    pages = [(page, text) for page, text in pages if text]
    return SourceDocument(path=path, source_type=source_type, title=title, pages=pages, document_sha256=raw_sha)


def chunk_text(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]:
    """Create deterministic tiktoken chunks with overlap; blank chunks are omitted."""
    if chunk_size_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_size_tokens must be > 0 and overlap must be in [0, chunk_size)")
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    step = chunk_size_tokens - overlap_tokens
    chunks: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + chunk_size_tokens]
        if not window:
            break
        value = _normalise(encoding.decode(window))
        if value:
            chunks.append(value)
        if start + chunk_size_tokens >= len(tokens):
            break
    return chunks


def iter_chunk_records(doc: SourceDocument, settings: Settings) -> Iterable[dict]:
    """Yield rows whose IDs remain stable on re-ingest of unchanged source content."""
    global_index = 0
    for page, page_text in doc.pages:
        for text in chunk_text(page_text, settings.chunk_size_tokens, settings.chunk_overlap_tokens):
            digest_material = f"{doc.document_sha256}|{page}|{global_index}|{text}"
            chunk_id = _sha256(digest_material)
            yield {
                "chunk_id": chunk_id,
                "document_sha256": doc.document_sha256,
                "chunk_sha256": _sha256(text),
                "source": str(doc.path),
                "source_type": doc.source_type,
                "title": doc.title,
                "page": page if page is not None else -1,
                "chunk_index": global_index,
                "text": text,
                "embedding_model": settings.embedding_model,
                "embedding_dimension": EMBEDDING_DIMENSION,
            }
            global_index += 1


class Embedder:
    """Lazily loaded local embedding model so API startup is predictable."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        if vectors.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Unexpected embedding dimensionality {vectors.shape[1]}; expected {EMBEDDING_DIMENSION}."
            )
        return np.asarray(vectors, dtype=np.float32).tolist()


def connect(settings: Settings):
    settings.db_path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(settings.db_path))


def _get_or_create_table(db, table_name: str, rows: list[dict]):
    if table_name in db.table_names():
        return db.open_table(table_name)
    return db.create_table(table_name, data=rows)


def ingest_path(corpus_path: str | Path, settings: Settings, embedder: Embedder | None = None) -> dict:
    """Ingest a file or folder. Merge-on-chunk_id prevents duplicate vectors."""
    start = perf_counter()
    target = Path(corpus_path)
    paths = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not paths:
        return {
            "files_seen": 0, "chunks_prepared": 0, "rows_inserted": 0, "rows_updated": 0,
            "table_row_count": 0, "embedding_model": settings.embedding_model,
            "embedding_dimension": EMBEDDING_DIMENSION, "elapsed_ms": round((perf_counter() - start) * 1000, 2),
        }

    rows: list[dict] = []
    for path in paths:
        rows.extend(iter_chunk_records(load_document(path), settings))
    unique_rows = {row["chunk_id"]: row for row in rows}
    rows = list(unique_rows.values())

    encoder = embedder or Embedder(settings.embedding_model)
    vectors = encoder.encode([row["text"] for row in rows])
    for row, vector in zip(rows, vectors, strict=True):
        row["vector"] = vector

    db = connect(settings)
    if settings.table_name in db.table_names():
        table = db.open_table(settings.table_name)
        before = table.count_rows()
        # Merge is idempotent: equal deterministic chunk IDs are updated, never appended.
        table.merge_insert("chunk_id").when_matched_update_all().when_not_matched_insert_all().execute(rows)
        after = table.count_rows()
        inserted = after - before
    else:
        table = _get_or_create_table(db, settings.table_name, rows)
        after = table.count_rows()
        inserted = after
    return {
        "files_seen": len(paths),
        "chunks_prepared": len(rows),
        "rows_inserted": inserted,
        "rows_updated": len(rows) - inserted,
        "table_row_count": after,
        "embedding_model": settings.embedding_model,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "elapsed_ms": round((perf_counter() - start) * 1000, 2),
    }
