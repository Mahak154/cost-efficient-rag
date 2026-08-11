"""Retrieval, grounded generation, and operational logging."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import OpenAI

from rag.config import Settings
from rag.ingest import Embedder, connect

logger = logging.getLogger(__name__)


def _quote_sql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


class RAGService:
    def __init__(self, settings: Settings, embedder: Embedder | None = None):
        self.settings = settings
        self.embedder = embedder or Embedder(settings.embedding_model)

    def table_row_count(self) -> int:
        db = connect(self.settings)
        return 0 if self.settings.table_name not in db.table_names() else db.open_table(self.settings.table_name).count_rows()

    def retrieve(self, question: str, top_k: int, source_type: str | None = None) -> tuple[list[dict[str, Any]], float]:
        started = perf_counter()
        db = connect(self.settings)
        if self.settings.table_name not in db.table_names():
            return [], round((perf_counter() - started) * 1000, 2)
        query_vector = self.embedder.encode([question])[0]
        query = db.open_table(self.settings.table_name).search(query_vector).metric("cosine")
        if source_type:
            if source_type not in {"pdf", "html", "md"}:
                raise ValueError("source_type must be one of: pdf, html, md")
            query = query.where(f"source_type = {_quote_sql(source_type)}", prefilter=True)
        rows = query.limit(top_k).to_list()
        for row in rows:
            # Lance cosine distance is zero for an exact match; expose a more intuitive similarity.
            row["score"] = round(max(-1.0, min(1.0, 1.0 - float(row.pop("_distance", 1.0)))), 5)
        return rows, round((perf_counter() - started) * 1000, 2)

    def _is_relevant(self, rows: list[dict[str, Any]]) -> bool:
        return bool(rows) and rows[0]["score"] >= self.settings.relevance_threshold

    @staticmethod
    def _context(rows: list[dict[str, Any]]) -> str:
        sections = []
        for row in rows:
            page_label = "n/a" if int(row["page"]) < 0 else str(row["page"])
            sections.append(
                f"[CHUNK {row['chunk_id']}] source={row['source']} page={page_label} "
                f"chunk_index={row['chunk_index']}\n{row['text']}"
            )
        return "\n\n".join(sections)

    def generate_grounded_answer(self, question: str, rows: list[dict[str, Any]]) -> tuple[str, dict[str, int | str | None], float]:
        started = perf_counter()
        if not self._is_relevant(rows):
            return (
                "I don’t have relevant context in the indexed corpus to answer that question. "
                "Please ingest a source that covers it or broaden the metadata filter.",
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "generator_model": None},
                round((perf_counter() - started) * 1000, 2),
            )
        if not os.getenv("OPENAI_API_KEY"):
            return (
                "Relevant context was retrieved, but generation is disabled because OPENAI_API_KEY is not set. "
                "Review the cited chunks below.",
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "generator_model": None},
                round((perf_counter() - started) * 1000, 2),
            )

        system = (
            "You are a precise retrieval-augmented QA assistant. Answer only with facts supported by "
            "the supplied CONTEXT. Each factual sentence must cite one or more chunk IDs in square brackets, "
            "for example [CHUNK abc123]. Do not cite a chunk that does not support the sentence. "
            "If the context does not fully answer the question, state exactly what is missing; do not use outside knowledge."
        )
        prompt = f"QUESTION:\n{question}\n\nCONTEXT:\n{self._context(rows)}"
        client = OpenAI()
        response = client.chat.completions.create(
            model=self.settings.generator_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_completion_tokens=500,
        )
        answer = (response.choices[0].message.content or "").strip()
        usage = response.usage
        tokens = {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            "generator_model": self.settings.generator_model,
        }
        return answer, tokens, round((perf_counter() - started) * 1000, 2)

    def ask(self, question: str, top_k: int, source_type: str | None = None) -> dict[str, Any]:
        total_started = perf_counter()
        rows, retrieval_ms = self.retrieve(question, top_k, source_type)
        answer, tokens, generation_ms = self.generate_grounded_answer(question, rows)
        no_context = not self._is_relevant(rows)
        total_ms = round((perf_counter() - total_started) * 1000, 2)
        # On abstention, expose no citations because no retrieved chunk was used as evidence.
        citations = [] if no_context else [
            {
                "chunk_id": row["chunk_id"], "source": row["source"],
                "page": None if int(row["page"]) < 0 else int(row["page"]),
                "chunk_index": int(row["chunk_index"]), "score": float(row["score"]),
                "excerpt": row["text"][:360],
            }
            for row in rows
        ]
        payload = {
            "answer": answer,
            "no_relevant_context": no_context,
            "citations": citations,
            "metrics": {
                "retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "total_ms": total_ms,
                "retrieved_chunk_count": len(rows), **tokens,
            },
        }
        self._log_query(question, source_type, payload)
        return payload

    def _log_query(self, question: str, source_type: str | None, payload: dict[str, Any]) -> None:
        """Append non-secret operational data. The full question is intentionally omitted from logs."""
        self.settings.log_file.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "question_chars": len(question), "source_type_filter": source_type,
            "no_relevant_context": payload["no_relevant_context"], **payload["metrics"],
        }
        with self.settings.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        logger.info("rag_query_metrics=%s", json.dumps(entry))
