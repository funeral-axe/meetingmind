# MeetingMind — Module 4: Advanced RAG

## 1. Kick-off — research setup

Status: planned; live baseline and improvement measurements are pending.

### Business problem
MeetingMind answers questions about meeting records, including decisions, deadlines, responsibilities and changes over time. Missing supporting evidence can lead to incomplete answers or incorrect business decisions. Relevant source excerpts must reach the generator within a limited context budget. The system should also avoid unsupported answers when no evidence exists.

### Original system (E0)
- Repository: https://github.com/funeral-axe/meetingmind
- Inspected upstream reference: `90b4bc6adc8c4fc170d7c9cb7cc052e591f2d1f6`. Record the actual local baseline commit separately.
- Python, Flask, PostgreSQL/pgvector, Ollama, BGE-M3 (1024 dimensions), local Qwen chat model.
- Exact cosine-distance retrieval, default Top-K = 6; optional metadata filters. No advanced reranking in the inspected baseline.
- Existing corpus: 36 synthetic meeting JSON files. Actual indexed chunk count and model configuration must be confirmed before evaluation.

### Target metrics (defined before measurement)
1. **Primary: macro annotated-evidence Recall@6** — mean over answerable queries of the fraction of annotated evidence IDs returned in the first six results. Captures evidence coverage, particularly when decisions depend on multiple meetings or historical changes.
2. **Secondary: macro annotated-evidence Precision@6** — mean fraction of retrieved excerpts that match annotated evidence. Protects the limited context budget against unnecessary excerpts. With six results per query, precision uses a denominator of six.

The existing evidence annotations include alternative supporting excerpts and historical information and are not exhaustive relevance judgments. These metrics are proxies, not complete semantic recall/precision or answer accuracy. Hit@6 and retrieval latency (median and p95) are diagnostic measures, not additional target metrics. The three unanswerable cases have no gold evidence and are excluded from these retrieval aggregates; separately inspect their generated answers and abstention behavior. Never pass expected answers or evidence IDs to the retriever or generator.

### Acceptance threshold
Relative improvement (%) = 100 × (enhanced − baseline) / baseline. At least one predefined target metric should improve by 30% or more above observed run-to-run variation. For example, 0.50 to 0.65 is +30% relative, or +15 percentage points. A zero baseline makes this relative calculation undefined; a baseline above 1/1.3 ≈ 0.7692 cannot achieve +30% on a metric bounded by 1. Do not redefine a metric or deliberately weaken E0 to obtain a pass. Report any ceiling or failure transparently.

### Evaluation protocol
- Freeze `evaluation/questions.json`, corpus files and original retrieval code before measuring E0. Use the existing 30 bilingual cases (27 answerable and 3 unanswerable per language). Russian and English variants are paired versions of the same questions, not independent samples.
- Main condition: unrestricted project scope, Top-K=6, same corpus and embedding model. Report each language and pooled macro average with equal weight per case-language pair. Three repeated passes per language; warm the embedding model before each measured pass. Record per-query source IDs, scores, latency and configuration. No external judge is needed for retrieval metrics.
- Additional operational condition: existing explicit project filter, reported separately if tested. Never supply a gold project filter only to the improved system.
- Record local commit, corpus/question hashes, model identifiers/digests where available, and indexed counts. Keep the synthetic corpus isolated from any private uploads. Preserve E0 raw results.
- Keep final K, corpus, questions, embedding model and filter scope fixed across E0/E1 unless a documented experiment specifically changes one factor. Use the same benchmark for all variants. Inspect per-category and per-question failures. Repeated deterministic retrieval runs measure operational stability, not independent statistical evidence; for final comparison report paired differences and, where practical, bootstrap intervals resampling question IDs with both languages together. If tuning repeatedly on these cases, disclose that results are development-set estimates and validate on independently annotated held-out questions before claiming generalization.

### Candidate enhancements (hypotheses, not results)
- If gold evidence is usually present in a larger candidate set but poorly ranked: cross-encoder reranking over a broader dense candidate pool, retaining six final excerpts.
- If gold evidence is missing from the candidate pool, especially for exact identifiers/names or alternative wording: hybrid lexical + dense retrieval with reciprocal rank fusion, or controlled query expansion. Choose after analyzing E0.
- Preserve explicit user-selected filters and latest-date semantics in the production retrieval path. Do not inject annotated gold IDs, reference answers or hard-coded question-specific logic.
- Evaluate a single change first. Record unsuccessful experiments and latency trade-offs as well as successful ones.

## 2. Baseline E0 — pending

Run the benchmark and append its measured summary. No baseline score is asserted yet.

## 3. Enhancement choice and implementation — pending

Record the E0 failure analysis, selected method, rationale, implementation and commit.

## 4. Re-evaluation and comparison — pending

Record the same metrics and conditions, relative and absolute changes, run-to-run variation, per-query examples and any regression. Include links to committed raw results.

## 5. Conclusion and limitations — pending

State whether the acceptance threshold was achieved, what the measurement supports, and what remains unverified (answer correctness, generalization, production load, etc.).
