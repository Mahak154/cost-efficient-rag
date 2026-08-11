# Cost-Efficient RAG with Embedded LanceDB

This repository implements a runnable **retrieval-augmented QA service** over PDF, HTML, and Markdown. It deliberately uses **embedded LanceDB** rather than an always-on managed vector index: the store runs inside the application process, persists to the local filesystem, and requires no separate database server. LanceDB documents its OSS offering as an embedded library suitable for local search and retrieval, with a migration path to distributed infrastructure if needs change.[1]

The deliverable includes idempotent ingestion, configurable token chunking, local embeddings, metadata-filtered vector retrieval, grounded cited answers, an explicit no-context branch, telemetry, a fixed 24-question evaluation harness, cost model, and visual evidence. It was tested on Ubuntu 24.04 with Python 3.11 and CPU-only local embeddings.

![Architecture diagram](docs/architecture.png)

## 1. Architecture and Design Choice

**Store: LanceDB (embedded OSS).** The decision is cost-led rather than a claim that embedded storage is universally superior. A lightly queried collection on a pod-based managed database can incur allocated capacity charges regardless of query volume. In contrast, embedded LanceDB lets a small RAG service pay for the VM and disk already required to run the API. Its table supports vector search, filtering, and a filesystem-backed deployment model, while the same table abstraction has a documented path to distributed LanceDB Enterprise if usage grows.[1]

The ingestion path parses PDF with `pypdf`, HTML with BeautifulSoup, and Markdown as UTF-8 text. It normalizes whitespace, chunks with **180 `cl100k_base` tokens** and **30-token overlap** by default, and creates a deterministic `SHA-256(document_bytes | page | chunk_index | chunk_text)` ID. The ID is the LanceDB merge key. Re-running unchanged input updates matched rows rather than inserting another vector, which makes re-ingestion idempotent. The first and second checked runs respectively inserted 7 and 0 rows; the persistent count remained 7 in both cases (`evidence/ingest_first.json`, `evidence/ingest_second.json`).

The local encoder is `sentence-transformers/all-MiniLM-L6-v2`; it produces **384-dimensional, L2-normalized** vectors. At query time, `POST /query` embeds the question, performs cosine top-*k* search, and accepts a `source_type` metadata filter (`pdf`, `html`, or `md`). The service abstains before generation if the best similarity is below `RAG_RELEVANCE_THRESHOLD` (default `0.35`) and returns an explicit `no_relevant_context=true` response. Otherwise, it prompts the generator with retrieved evidence only and requires chunk-ID citations in each factual sentence.

| Design element | Choice | Why it is defensible |
| --- | --- | --- |
| Vector store | Embedded LanceDB | No separate always-on vector service; local persistence and vector/metadata search.[1] |
| Chunking | 180 tokens, 30 overlap, configurable by environment | Keeps the default below the selected MiniLM encoder’s practical input budget while retaining boundary context. |
| Embeddings | `all-MiniLM-L6-v2`, 384 dimensions, normalized | Local, no per-vector embedding API cost during ingestion; the dimensionality is stored in every row. |
| Retrieval | Cosine top-*k*, default 5 | Parameterized through both API and CLI; the evaluator uses *k*=5. |
| Metadata filter | `source_type` | Demonstrates filtered retrieval without a separate index or application-side post-filter. |
| Idempotency | deterministic content-aware chunk ID + `merge_insert` | Stable re-ingest updates instead of appending duplicate vectors. |
| Abstention | score threshold before LLM | Prevents an LLM call and avoids a fabricated answer when the store has no credible context. |

## 2. Setup and Run

### Prerequisites

Use **Python 3.11+**, `pip`, and Linux/macOS. The demo was evaluated on Ubuntu 24.04 with CPU-only embeddings. LanceDB runs locally, so there is **no external vector database service** to provision. An OpenAI-compatible `OPENAI_API_KEY` and `OPENAI_API_BASE` are required only for generated answers and LLM-as-judge scores; ingestion, retrieval, health checks, and abstention work without them.

### Environment variables

Copy `.env.example` and populate only the variables needed in your environment. No secret is hardcoded or committed.

| Variable | Purpose | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | Generator/judge credential | unset |
| `OPENAI_API_BASE` | OpenAI-compatible base URL | SDK default |
| `RAG_DB_URI` | LanceDB local directory | `./data/lancedb` |
| `RAG_TABLE_NAME` | Lance table name | `chunks` |
| `RAG_EMBEDDING_MODEL` | Local SentenceTransformer model | `sentence-transformers/all-MiniLM-L6-v2` |
| `RAG_GENERATOR_MODEL` | Grounded answer model | `gpt-5-mini` |
| `RAG_JUDGE_MODEL` | Answer-quality judge model | `gpt-5-mini` |
| `RAG_CHUNK_SIZE_TOKENS` | Token chunk size | `180` |
| `RAG_CHUNK_OVERLAP_TOKENS` | Token overlap | `30` |
| `RAG_DEFAULT_TOP_K` | Default number of results | `5` |
| `RAG_RELEVANCE_THRESHOLD` | Minimum best similarity for generation | `0.35` |
| `RAG_LOG_PATH` | JSONL telemetry path | `./logs/query_metrics.jsonl` |

### Installation

```bash
git clone <YOUR_REPOSITORY_URL>
cd cost_efficient_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY / OPENAI_API_BASE in your shell or source .env with your preferred dotenv tool.
```

### Build the reproducible demonstration corpus

```bash
python3 scripts/build_demo_corpus.py
# Creates 7 mixed-format files: 1 PDF, 2 HTML, and 4 Markdown.
```

### Ingest PDF/HTML/Markdown

```bash
python3 -m rag.cli ingest data/corpus
```

The result reports files seen, chunk count, inserts/updates, final row count, model, dimension, and elapsed time. Re-run the same command to prove idempotency: `rows_inserted` must become `0` and `table_row_count` must be unchanged.

### Run the HTTP service and query it

```bash
uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
curl -s http://127.0.0.1:8000/health | jq

curl -s -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is the annual wellbeing allowance?","top_k":3,"source_type":"html"}' | jq
```

A successful query returns a grounded answer with in-text `[CHUNK …]` citations, structured source excerpts, `no_relevant_context`, and `retrieval_ms`, `generation_ms`, `total_ms`, retrieved chunk count, and model token usage. The same operational metrics are appended to `logs/query_metrics.jsonl`; raw questions are intentionally not logged. A captured end-to-end example is in `evidence/query_example.json`.

To use the CLI instead:

```bash
python3 -m rag.cli ask 'What is the annual wellbeing allowance?' --top-k 3 --source-type html
python3 -m rag.cli ask 'Who is the company CEO?' --top-k 5
```

The second call is an explicit negative-control question and should answer that no relevant context is indexed.

## 3. Evaluation Method

The fixed set is `evaluation/questions.json` with **24 questions**: 22 answerable questions spanning the PDF, HTML, and Markdown corpus, plus two unanswerable negative controls. Each answerable question has a pre-labelled source document and one or more short gold answers. At ingest time, the harness resolves the source document to deterministic chunk IDs; a chunk is relevant **only when its ID belongs to that pre-labelled document**. The current demo documents are deliberately shorter than the chunk ceiling, so each source has one labelled chunk. This label design is reproducible but should be replaced by adjudicated chunk-level labels for a larger production corpus.

Run the complete evaluation:

```bash
python3 -m rag.evaluate --top-k 5 --latency-repeats 5 --output results/evaluation_results.json
python3 scripts/plot_costs.py
```

The harness computes:

| Layer | Metric | Implementation |
| --- | --- | --- |
| Retrieval | Recall@5 / Hit Rate | Mean fraction of labelled relevant chunks retrieved / fraction of questions with at least one relevant hit. |
| Retrieval | MRR | Reciprocal rank of the first relevant chunk, averaged across answerable questions. |
| Retrieval | nDCG@5 | Binary-gain discounted cumulative gain normalized by the ideal ranking. |
| Retrieval | Context precision | Relevant retrieved chunks divided by returned chunks, averaged per question. |
| Answer | Faithfulness and answer relevance | Independent `gpt-5-mini` LLM judge, strict 1–5 JSON scores normalized to 0–1. The judge sees only API-returned excerpts. |
| Answer | Exact match / token F1 | SQuAD-style normalization over the short reference answers. This deliberately penalizes verbose generated prose. |
| Safety | Abstention accuracy | Whether `no_relevant_context` matches the two negative controls. |
| Performance | p50/p95 retrieval latency | 120 warm-cache samples (24 questions × 5 retrieval-only repeats), excluding generation. |

## 4. Measured Results

These values are read from `results/evaluation_results.json`, generated by the command above. The corpus contains only 7 vectors and is useful as a functional, labelled acceptance test—not a claim of 10M-vector latency.

| Retrieval metric (*k*=5, 22 answerable questions) | Result |
| --- | ---: |
| Recall@5 | **1.0000** |
| Hit Rate@5 | **1.0000** |
| MRR | **0.9773** |
| nDCG@5 | **0.9832** |
| Context precision | **0.2000** |

| Answer and safety metric | Result | Interpretation |
| --- | ---: | --- |
| Faithfulness (LLM judge) | **0.9636** | The judge found most generated claims supported by the supplied excerpts. |
| Answer relevance (LLM judge) | **1.0000** | Generated answers directly addressed the fixed questions under this small corpus. |
| Exact match | **0.0000** | The generator produces explanatory, cited sentences rather than terse gold strings. |
| Token F1 | **0.2479** | Lower lexical overlap exposes a verbosity/citation mismatch; it should not be hidden by the high judge score. |
| Abstention accuracy | **1.0000** | Both unanswerable questions triggered the no-context path. |

| Latency metric | Measured value | Conditions |
| --- | ---: | --- |
| Retrieval p50 | **13.16 ms** | 120 warm-cache retrieval-only samples; 7-vector corpus; CPU local embedding; *k*=5. |
| Retrieval p95 | **18.00 ms** | Same conditions; includes local query embedding plus LanceDB search. |
| End-to-end p95 | **8,493.86 ms** | Includes remote LLM generation; therefore not a vector-store-only claim. |

The apparent tension between perfect Recall@5 and **0.20 context precision** is intentional evidence, not a cherry-picked metric. Every answer source was found, but *k*=5 returns approximately four distractor chunks in this tiny corpus. Reducing *k*, adding a reranker, or adding a stricter similarity cutoff can improve context precision; those changes may also reduce recall. The weak link is therefore **context selection and answer concision**, not first-hit retrieval on this narrow acceptance corpus. The lexical EM/F1 result reinforces that the cited generator is more verbose than the short answer keys.

## 5. Cost Comparison

![Monthly cost comparison](docs/cost_comparison.png)

The following is a **normalized, storage/serving-only** comparison, not a vendor quote. It holds vector dimension at **768** to use Pinecone’s published p1 capacity reference directly. The running demo itself uses 384-dimensional MiniLM vectors, so this normalization is conservative for neither provider and must not be interpreted as the deployment bill for the seven-vector demo.

Pinecone documents approximately **1M 768-dimensional vectors per p1 pod**, with pod size scaling by doubling capacity at each size step.[3] For the comparison, a legacy p1.x1 baseline is priced at **$0.096 per pod-hour** and 730 hours/month, or $70.08 per continuously allocated pod; this rate is explicitly an assumption rather than current new-customer availability. Pinecone has stated that pod-based indexes are legacy/unavailable to new customers, so a current procurement should obtain a serverless or dedicated-node quote instead.[3] Its current price page lists a $50/month minimum for Standard and usage charges for storage, writes, and reads, illustrating why workload details matter.[2]

| Vectors (768-d normalized) | Embedded LanceDB hosting estimate | Managed p1.x1 pods | Managed estimate | Monthly saving | Saving |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100K | $8.00 | 1 | $70.08 | $62.08 | 88.6% |
| 1M | $15.00 | 1 | $70.08 | $55.08 | 78.6% |
| 10M | $72.00 | 10 | $700.80 | $628.80 | 89.7% |

The LanceDB-side estimates are transparent placeholders for a single-region VM, attached block storage, and a 20% backup allowance: $8/month at 100K, $15/month at 1M, and $72/month at 10M. They exclude redundancy across availability zones, operational labor, backup restore drills, and a high-availability API tier. Both sides exclude embedding requests, LLM tokens, object storage, egress, and application compute unrelated to retrieval. Do not use these estimates for procurement without replacing each line with a regional quote and workload-based query/write volumes.

## 6. Trade-offs and Switching Criteria

LanceDB was chosen over FAISS because it persists vectors and structured metadata in one local table, and over ChromaDB because the project needed simple file-backed embedding persistence without another service process. Qdrant and pgvector are strong alternatives when a long-lived server or relational joins are already operational requirements. The cost advantage here is real only when the team accepts responsibility for storage, backup, monitoring, and scaling.

I would switch to a managed vector service when the application needs multi-node high availability, independent scaling of reads and writes, operational SLOs, cross-region replication, online capacity management, tenant isolation at large scale, or a sustained high-QPS workload that makes a single embedded process a bottleneck. I would also switch if the operational cost of backup/restore validation, schema migrations, security hardening, and on-call response exceeds the estimated infrastructure saving. LanceDB’s documented local-to-enterprise path makes this a migration rather than a rewrite.[1]

The no-context guard is deliberately simple: it uses the highest cosine similarity threshold. It is testable and blocks the LLM call, but needs calibration on a held-out mix of answerable and unanswerable production questions. In a production setting, I would tune the threshold against abstention precision/recall and potentially add a lightweight reranker or a query-classifier for out-of-domain detection.

## 7. Repository Layout and Evidence

```text
rag/                 FastAPI app, config, ingestion, retrieval, CLI, evaluation
scripts/             Demo corpus and cost-chart generators
data/corpus/         Reproducible PDF/HTML/Markdown test corpus
evaluation/          Fixed 24-question dataset with labels and gold answers
results/             Machine-readable all-layer evaluation results
evidence/            Ingest/re-ingest, query, evaluator, and visual-validation evidence
docs/                Mermaid architecture source, rendered diagram, chart
```

`evidence/` has reproducible command outputs rather than altered screenshots. A candidate can run the commands above, open the files, and capture terminal screenshots required by a submission template. The reflection prompts in the supplied template should be completed personally; this repository intentionally does not fabricate first-person reflection or AI-use disclosures.

## References

[1] [LanceDB documentation — embedded OSS and local-to-enterprise deployment](https://docs.lancedb.com/)

[2] [Pinecone pricing — current plan minimums and usage dimensions](https://www.pinecone.io/pricing/)

[3] [Pinecone documentation — pod-based index capacity and scaling](https://docs.pinecone.io/guides/indexes/pods/understanding-pod-based-indexes)
