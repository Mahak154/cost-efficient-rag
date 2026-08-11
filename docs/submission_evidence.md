# Applied AI / ML Engineering — Take-Home Assignment

## Candidate details

| Field | Entry |
| --- | --- |
| Full name | Mahak Rathee |
| Email | mahakrathee967@gmail.com |
| Date submitted | 11-08-2026 |
| Repository link | `REPLACE_WITH_YOUR_REPOSITORY_URL` |
| Total time spent | `CANDIDATE_TO_ENTER` |
| Problem 1 — vector store chosen | LanceDB (embedded OSS) |
| Problem 2 — judge model / generator model | judge: `gpt-5-mini` · generator: `gpt-5-mini` |

## Problem 1 — Cost-Efficient RAG Application

### 1.1 Architecture Diagram / Flowchart

![RAG architecture](architecture.png)

The service parses PDF, HTML, and Markdown; chunks each normalized source at 180 `cl100k_base` tokens with 30-token overlap; builds deterministic SHA-256 chunk IDs; embeds chunks with `sentence-transformers/all-MiniLM-L6-v2` at 384 dimensions; and merges records into embedded LanceDB. The query path embeds the question, optionally filters on `source_type`, executes top-*k* cosine retrieval, abstains before generation if the best score is below 0.35, or otherwise sends retrieved context to a grounded generator that must cite the chunk IDs it uses. It logs latency, chunk count, and token usage per query.

### 1.2 Setup & Run Instructions

**Prerequisites.** Python 3.11+, Linux/macOS, CPU-only execution for the supplied demo, and no separate vector DB server. The optional generator and LLM-judge require `OPENAI_API_KEY` and `OPENAI_API_BASE`; ingestion and retrieval do not.

**Environment variables.** `OPENAI_API_KEY`, `OPENAI_API_BASE`, `RAG_DB_URI`, `RAG_TABLE_NAME`, `RAG_EMBEDDING_MODEL`, `RAG_GENERATOR_MODEL`, `RAG_JUDGE_MODEL`, `RAG_CHUNK_SIZE_TOKENS`, `RAG_CHUNK_OVERLAP_TOKENS`, `RAG_DEFAULT_TOP_K`, `RAG_RELEVANCE_THRESHOLD`, and `RAG_LOG_PATH`. Names and defaults are in `.env.example`; no values are committed.

```bash
git clone <YOUR_REPOSITORY_URL>
cd cost_efficient_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/build_demo_corpus.py
python3 -m rag.cli ingest data/corpus
uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the annual wellbeing allowance?","top_k":3,"source_type":"html"}' | jq
```

**Vector store chosen + one-line why.** LanceDB embedded OSS was selected because it provides local persisted vector-and-metadata search without an always-on database service, while retaining a documented migration path to distributed infrastructure.[1]

### 1.3 Evaluation Results

#### 1.3.1 Retrieval metrics

| k used | Metric | Value | How computed / notes |
| ---: | --- | ---: | --- |
| 5 | Recall@k | 1.0000 | Mean fraction of labelled relevant chunks retrieved across 22 answerable questions. |
| 5 | Hit Rate@k | 1.0000 | Fraction of answerable questions with at least one labelled relevant chunk in top 5. |
| 5 | MRR | 0.9773 | Mean reciprocal rank of the first relevant chunk. |
| 5 | nDCG@k | 0.9832 | Binary-gain nDCG using chunk-document relevance labels. |
| 5 | Context precision | 0.2000 | Relevant returned chunks / returned chunks. A chunk is relevant iff its deterministic ID belongs to the pre-labelled source document for the question. |

The 24-question fixed set has 22 answerable questions across 7 mixed-format source files and two unanswerable negative controls. The corpus is small (7 indexed chunks), so the results establish functional correctness and a reproducible IR methodology rather than a production-scale quality claim.

#### 1.3.2 Answer quality

| Metric | Score | Method | Notes |
| --- | ---: | --- | --- |
| Faithfulness / groundedness | 0.9636 | `gpt-5-mini` LLM judge; 1–5 normalized to 0–1 | The judge sees only returned excerpts and the answer. |
| Answer relevance | 1.0000 | `gpt-5-mini` LLM judge; 1–5 normalized to 0–1 | The fixed questions were directly answered. |
| EM | 0.0000 | SQuAD-style normalization vs short gold answers | Verbose cited prose is penalized; result is reported rather than suppressed. |
| F1 | 0.2479 | Token overlap vs short gold answers | The main weakness is concision/lexical match, not first-hit retrieval. |
| Abstention accuracy | 1.0000 | Two explicit no-context questions | Both negative controls returned `no_relevant_context=true`. |

#### 1.3.3 Cost comparison across scale

| Vectors (768-d normalized) | Embedded LanceDB host ($/mo) | Managed p1.x1 baseline ($/mo) | Savings / notes |
| ---: | ---: | ---: | --- |
| 100K | 8.00 | 70.08 | $62.08 / 88.6%; one allocated managed pod. |
| 1M | 15.00 | 70.08 | $55.08 / 78.6%; one allocated managed pod. |
| 10M | 72.00 | 700.80 | $628.80 / 89.7%; ten managed pods. |

**Pricing assumptions.** The managed baseline uses the documented p1 reference of approximately 1M 768-dimensional vectors per pod and a stated legacy $0.096 per pod-hour × 730 hours/month assumption.[2] The local estimate is single-region VM + block storage + 20% backup allowance at $8/$15/$72. It excludes embeddings, LLM tokens, egress, high availability, redundancy, operations labor, and unrelated application compute. The operating RAG configuration uses 384-dimensional embeddings; the comparison normalizes to 768 dimensions to make the managed capacity assumption explicit. Pod indexes are now legacy/unavailable to new customers, so use current serverless/dedicated quotes before procurement.[2] Current managed pricing also has plan minimums and read/write/storage variables.[3]

![Cost comparison](cost_comparison.png)

#### 1.3.4 Latency

| Metric | Value (ms) | Notes / conditions |
| --- | ---: | --- |
| Retrieval p50 | 13.16 | 120 warm-cache retrieval-only samples: 24 questions × 5 repeats, *k*=5, 7-vector corpus, CPU local embedding. |
| Retrieval p95 | 18.00 | Same conditions. This is not a 10M-vector latency claim. |
| End-to-end p95 | 8,493.86 | Includes remote LLM generation; it should not be attributed to LanceDB alone. |

### 1.4 Design Decisions & Trade-offs

**Why this vector store over the others on the list?** LanceDB provided a low-ops embedded table with persisted vectors, text, and metadata. FAISS would require separate persistence and metadata handling; ChromaDB is viable but was not selected because the file-backed Lance table was sufficient; Qdrant and pgvector become more attractive when a service process or relational joins are desired. The choice accepts self-managed operational responsibility in exchange for low idle cost.

**Chunking strategy (size / overlap) and why — what degraded at other settings?** The default is 180 tokens with 30-token overlap, using `cl100k_base` tokenization. The selected MiniLM encoder has a limited practical input budget, so substantially larger chunks risk truncating material before embedding. The overlap keeps short boundary context. This demo did not claim a broad hyperparameter sweep; larger chunks and overlap must be re-evaluated on a production corpus with adjudicated labels.

**Embedding model + dimensionality, and the cost/quality trade-off behind it.** `sentence-transformers/all-MiniLM-L6-v2` emits local 384-dimensional normalized embeddings. Its advantages are no external embedding API cost for ingestion and a small local model. The trade-off is that a compact general-purpose model can underperform larger or domain-tuned embeddings, especially on specialist terminology.

**How you handle “no relevant context” without hallucinating.** The highest retrieved cosine score must meet `RAG_RELEVANCE_THRESHOLD` (default 0.35) before the generator is called. Otherwise the response explicitly says the indexed corpus lacks relevant context and returns `no_relevant_context=true`. The threshold needs production calibration using in-domain answerable and unanswerable queries.

**Idempotent re-ingest: how do you guarantee no duplicate vectors?** Every chunk ID is a SHA-256 hash of the source bytes, page, global chunk index, and normalized chunk text. LanceDB performs `merge_insert("chunk_id")`: existing IDs update and new IDs insert. The captured repeated ingestion shows 7 rows after the first pass and still 7 after the second, with zero additional inserts.

**Which trade-offs did you knowingly accept, and when would you switch back to a managed DB?** The system accepts a single-node availability and self-managed backup, monitoring, scaling, and recovery. I would choose managed infrastructure for independent read/write scaling, high availability, multi-region deployment, formal SLOs, heavy sustained QPS, large multi-tenant workloads, or when on-call and operational labor cost more than the infrastructure savings.

### 1.5 Subtask Evidence & Reflection

**Screenshot — end-to-end query.** `evidence/query_example.json` contains the full cited response and telemetry. Capture a terminal/browser screenshot after running the command in §1.2. It shows `retrieval_ms`, `generation_ms`, `total_ms`, `retrieved_chunk_count`, and token usage.

**Screenshot — idempotent re-ingest.** `evidence/ingest_first.json` and `evidence/ingest_second.json` show 7 rows after both runs; the second run reports `rows_inserted: 0`. Capture a terminal screenshot after rerunning the ingestion command.

> **Candidate action required.** Complete the following three reflection fields personally, in your own words, as the supplied template requires. They are deliberately not generated here.

**Walk through one query (your own words).** `CANDIDATE_TO_WRITE`

**Something that broke first time.** `CANDIDATE_TO_WRITE`

**AI usage disclosure.** `CANDIDATE_TO_WRITE_ACCURATELY`

## References

[1] [LanceDB documentation — embedded OSS deployment](https://docs.lancedb.com/)

[2] [Pinecone documentation — pod capacity, scaling, and legacy status](https://docs.pinecone.io/guides/indexes/pods/understanding-pod-based-indexes)

[3] [Pinecone pricing — plan minimums and usage dimensions](https://www.pinecone.io/pricing/)
