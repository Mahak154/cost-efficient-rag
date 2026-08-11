# Visual Validation Notes

The rendered architecture diagram is legible at full resolution and includes all required stages: mixed-format ingestion, token chunking with defaults, deterministic IDs, local embedding, LanceDB storage with metadata, top-k cosine retrieval, optional source-type filter, relevance threshold, explicit no-context branch without an LLM call, cited answer, and JSONL telemetry.

The cost chart is legible and accurately reflects the generated evaluation result rows: LanceDB host estimates of $8, $15, and $72 per month versus the normalized managed pod baseline of $70.08, $70.08, and $700.80 at 100K, 1M, and 10M vectors. The chart visibly discloses excluded cost categories.
