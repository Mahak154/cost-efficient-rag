"""Reproducible three-layer evaluation for the RAG service."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import numpy as np
from openai import OpenAI

from rag.config import Settings
from rag.ingest import connect, ingest_path
from rag.service import RAGService


def normalize(text: str) -> str:
    text = re.sub(r"\[CHUNK [^\]]+\]", "", text, flags=re.I)
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(re.findall(r"[\w$%/-]+", text))


def exact_match(answer: str, golds: list[str]) -> float:
    candidate = normalize(answer)
    return float(any(candidate == normalize(gold) for gold in golds))


def token_f1(answer: str, golds: list[str]) -> float:
    candidate = normalize(answer).split()
    best = 0.0
    for gold in golds:
        reference = normalize(gold).split()
        overlap = sum((Counter(candidate) & Counter(reference)).values())
        if not candidate or not reference:
            score = float(candidate == reference)
        elif overlap == 0:
            score = 0.0
        else:
            precision, recall = overlap / len(candidate), overlap / len(reference)
            score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def percentile(values: list[float], point: float) -> float:
    return round(float(np.percentile(np.asarray(values), point)), 2)


def source_labels(settings: Settings, source_name: str) -> set[str]:
    table = connect(settings).open_table(settings.table_name)
    # Some LanceDB versions do not accept projection arguments in to_pandas().
    frame = table.to_pandas()[["chunk_id", "source"]]
    return set(frame.loc[frame["source"].str.endswith(source_name), "chunk_id"].tolist())


def judge_answer(question: str, answer: str, contexts: list[dict[str, Any]], model: str) -> dict[str, Any]:
    """Score faithfulness and relevance 1–5 with a small, structured LLM judge."""
    fallback = {"faithfulness": 0, "relevance": 0, "rationale": "Judge unavailable"}
    if not os.getenv("OPENAI_API_KEY"):
        return fallback
    evidence = "\n\n".join(
        f"[CHUNK {row['chunk_id']}]\n{row['excerpt']}" for row in contexts
    )
    prompt = f"""Assess a RAG answer strictly against its retrieved evidence.
Question: {question}
Answer: {answer}
Evidence:\n{evidence}

Return JSON only using this schema: {{"faithfulness": integer 1-5, "relevance": integer 1-5, "rationale": string}}.
Faithfulness is 5 only when all material claims are supported by the evidence; 1 means unsupported or contradictory.
Relevance is 5 only when the answer directly answers the question; 1 means it does not. Treat a correct explicit abstention as 5 for both only when evidence does not answer the question."""
    try:
        response = OpenAI().chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": "You are a rigorous, neutral RAG evaluator. Output JSON only."}, {"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "rag_judgement", "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "faithfulness": {"type": "integer", "minimum": 1, "maximum": 5},
                            "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
                            "rationale": {"type": "string"},
                        },
                        "required": ["faithfulness", "relevance", "rationale"],
                        "additionalProperties": False,
                    },
                },
            },
            max_completion_tokens=220,
        )
        return json.loads(response.choices[0].message.content or "{}")
    except Exception as exc:  # A network/model issue should not conceal retrieval results.
        return {**fallback, "rationale": f"Judge unavailable: {type(exc).__name__}"}


def cost_comparison() -> dict[str, Any]:
    """Cost model intentionally isolates vector-store hosting, not LLM/embedding API spend."""
    hours = 730
    managed_pod_hourly_usd = 0.096  # Legacy Pinecone p1.x1 benchmark; explicit in README.
    local_estimates = {100_000: 8.0, 1_000_000: 15.0, 10_000_000: 72.0}
    rows = []
    for vectors, local_cost in local_estimates.items():
        pods = max(1, math.ceil(vectors / 1_000_000))
        managed_cost = round(pods * managed_pod_hourly_usd * hours, 2)
        rows.append({
            "vectors": vectors,
            "lancedb_embedded_hosting_usd_month": local_cost,
            "managed_pinecone_p1_x1_usd_month": managed_cost,
            "managed_pods": pods,
            "savings_usd_month": round(managed_cost - local_cost, 2),
            "savings_percent": round((1 - local_cost / managed_cost) * 100, 1),
        })
    return {
        "scope": "Storage/serving only; excludes embeddings, LLM tokens, data transfer, and labor.",
        "assumptions": {
            "embedding_dimension": 768,
            "managed_baseline": "Legacy Pinecone p1.x1 pods, 1M 768-dimensional vectors per pod, $0.096/pod-hour, 730 h/month.",
            "lancedb_hosting": "Illustrative single-region self-hosted VM + block storage + 20% backup allowance: $8/$15/$72 at 100K/1M/10M vectors.",
        },
        "rows": rows,
    }


def run(settings: Settings, questions_path: Path, corpus_path: Path, output_path: Path, top_k: int, latency_repeats: int) -> dict[str, Any]:
    if not (settings.db_path / f"{settings.table_name}.lance").exists():
        ingest_path(corpus_path, settings)
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    service = RAGService(settings)
    # Warm local model and file-backed store; report warm retrieval separately from generation.
    service.retrieve("warmup", 1)

    answerable: list[dict[str, Any]] = []
    abstentions: list[dict[str, Any]] = []
    per_question: list[dict[str, Any]] = []
    for item in questions:
        response = service.ask(item["question"], top_k=top_k)
        retrieved_ids = [citation["chunk_id"] for citation in response["citations"]]
        if item.get("expected_no_context"):
            abstentions.append({"id": item["id"], "expected": True, "observed": response["no_relevant_context"]})
            per_question.append({**item, "response": response, "retrieved_ids": retrieved_ids, "judge": None})
            continue
        relevant = source_labels(settings, item["relevant_source"])
        ranks = [index + 1 for index, chunk_id in enumerate(retrieved_ids) if chunk_id in relevant]
        hit = int(bool(ranks))
        first_rank = ranks[0] if ranks else None
        # All chunks from the single source document are annotated relevant. This is deliberate and documented.
        recall = len(set(retrieved_ids) & relevant) / len(relevant) if relevant else 0.0
        dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), top_k) + 1))
        ndcg = dcg / ideal if ideal else 0.0
        precision = len(set(retrieved_ids) & relevant) / len(retrieved_ids) if retrieved_ids else 0.0
        row = {
            "id": item["id"], "hit_at_k": hit, "recall_at_k": recall,
            "reciprocal_rank": 1 / first_rank if first_rank else 0.0,
            "ndcg_at_k": ndcg, "context_precision": precision,
            "em": exact_match(response["answer"], item["gold_answers"]),
            "f1": token_f1(response["answer"], item["gold_answers"]),
        }
        judge = judge_answer(item["question"], response["answer"], response["citations"], settings.judge_model)
        answerable.append(row | {"faithfulness": judge["faithfulness"], "answer_relevance": judge["relevance"]})
        per_question.append({**item, "response": response, "retrieved_ids": retrieved_ids, "relevant_chunk_ids": sorted(relevant), "metrics": row, "judge": judge})

    latency_ms: list[float] = []
    for item in questions:
        for _ in range(latency_repeats):
            _, value = service.retrieve(item["question"], top_k=top_k)
            latency_ms.append(value)
    retrieval = {
        "k": top_k, "evaluated_questions": len(answerable),
        "recall_at_k": round(mean(row["recall_at_k"] for row in answerable), 4),
        "hit_rate_at_k": round(mean(row["hit_at_k"] for row in answerable), 4),
        "mrr": round(mean(row["reciprocal_rank"] for row in answerable), 4),
        "ndcg_at_k": round(mean(row["ndcg_at_k"] for row in answerable), 4),
        "context_precision": round(mean(row["context_precision"] for row in answerable), 4),
        "relevance_definition": "A retrieved chunk is relevant iff its deterministic chunk_id belongs to the document pre-labelled for that question. All chunks in the short labelled document are considered relevant.",
    }
    answer = {
        "judge_model": settings.judge_model,
        "judge_scale": "1-5; mean divided by 5 is reported as a 0-1 score.",
        "faithfulness": round(mean(row["faithfulness"] for row in answerable) / 5, 4),
        "answer_relevance": round(mean(row["answer_relevance"] for row in answerable) / 5, 4),
        "em": round(mean(row["em"] for row in answerable), 4),
        "f1": round(mean(row["f1"] for row in answerable), 4),
        "answerable_questions": len(answerable),
        "abstention_accuracy": round(mean(int(r["observed"] == r["expected"]) for r in abstentions), 4),
        "abstention_cases": len(abstentions),
    }
    latency = {
        "samples": len(latency_ms), "warm_cache": True,
        "retrieval_p50_ms": percentile(latency_ms, 50), "retrieval_p95_ms": percentile(latency_ms, 95),
        "end_to_end_p95_ms": percentile([row["response"]["metrics"]["total_ms"] for row in per_question], 95),
    }
    result = {
        "run_metadata": {"questions": len(questions), "top_k": top_k, "latency_repeats": latency_repeats, "embedding_model": settings.embedding_model, "embedding_dimension": 384, "generator_model": settings.generator_model},
        "retrieval": retrieval, "answer_quality": answer, "latency": latency, "cost_comparison": cost_comparison(), "per_question": per_question,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--questions", default="evaluation/questions.json")
    parser.add_argument("--corpus", default="data/corpus")
    parser.add_argument("--output", default="results/evaluation_results.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--latency-repeats", type=int, default=5)
    args = parser.parse_args()
    result = run(Settings(), Path(args.questions), Path(args.corpus), Path(args.output), args.top_k, args.latency_repeats)
    print(json.dumps({key: result[key] for key in ("retrieval", "answer_quality", "latency", "cost_comparison")}, indent=2))


if __name__ == "__main__":
    main()
