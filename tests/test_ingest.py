from pathlib import Path

import tiktoken

from rag.config import Settings
from rag.ingest import SourceDocument, chunk_text, iter_chunk_records


def test_chunk_text_respects_overlap_and_returns_content():
    text = " ".join(f"token{i}" for i in range(80))
    chunks = chunk_text(text, chunk_size_tokens=20, overlap_tokens=5)
    assert len(chunks) >= 4
    # Assert overlap in the actual tokenizer token space rather than word space.
    encoding = tiktoken.get_encoding("cl100k_base")
    first_tokens = encoding.encode(chunks[0])
    second_tokens = encoding.encode(chunks[1])
    assert first_tokens[-5:] == second_tokens[:5]


def test_chunk_ids_are_stable_for_unchanged_source():
    document = SourceDocument(
        path=Path("fixture.md"),
        source_type="md",
        title="Fixture",
        pages=[(None, "A small deterministic test document with enough words for a chunk.")],
        document_sha256="a" * 64,
    )
    settings = Settings(chunk_size_tokens=20, chunk_overlap_tokens=3)
    first = list(iter_chunk_records(document, settings))
    second = list(iter_chunk_records(document, settings))
    assert [row["chunk_id"] for row in first] == [row["chunk_id"] for row in second]
    assert first[0]["embedding_dimension"] == 384
