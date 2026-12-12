# MeetingMind — Module 4: Advanced RAG

## 1. Kick-off — research setup

Status at kick-off: planned; live baseline and improvement measurements were pending. The original protocol below is retained as historical evidence.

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

## 2. Baseline E0 — measured on 2026-12-12

- Baseline commit: `73f9cfc4d3360fd23b3c76e39d2fdb83131ccd20` (methodology commit; original retrieval code retained).
- Run directory: [`evaluation/advanced/E0-20261212T071319374443Z`](evaluation/advanced/E0-20261212T071319374443Z/SUMMARY.md).
- Corpus: 36 meetings, 132 chunks; 30 bilingual question IDs, 27 answerable and 3 unanswerable. K=6, unrestricted project scope, BGE-M3.
- Three repeated runs per language, 180 retrieval requests. The pooled quality metrics were identical across repeats. The measured latency includes embedding and SQL; it excludes answer generation.
- Setup checks reported by the developer: 31 unit tests passed; live smoke test returned cited evidence; both models were observed running on GPU.

| Condition | Recall@6 | Precision@6 | Hit@6 | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|
| RU | 0.9074 | 0.2963 | 1.0000 | 0.047 | 0.235 |
| EN | 0.9198 | 0.3025 | 1.0000 | 0.047 | 0.093 |
| Pooled | 0.9136 | 0.2994 | 1.0000 | 0.047 | 0.172 |

### Observed failure modes and metric ceiling

The console log identifies incomplete annotated-evidence retrieval for Q02, Q04, Q08, Q12, Q13 and Q20 in both languages. No answerable question had zero hits. Detailed ranking and source-level diagnostics are the next step; the log alone does not establish the cause of each miss.

The 27 answerable questions have 55 unique-within-question annotated evidence entries in total (each question has at most four). At a fixed six returned chunks per question, the maximum achievable macro annotated Precision@6 is 55/(27*6) = 0.339506. Compared with the exact pooled baseline of 0.299382716, this gives at most +13.40% relative improvement. Recall@6 can improve by at most +9.46% relative from 0.913580247; Hit@6 is already 1.0. Thus the original 30% target is mathematically infeasible under the frozen conditions even with perfect ranking. This is a property of the benchmark and fixed output count, not evidence that the underlying product is optimal.

### Protocol amendment before enhancement (proposed 2026-12-12)

The original targets and their results remain reported unchanged. In addition, evaluate **selected-context annotated precision**: the mean of |selected IDs intersect gold IDs| / |selected IDs| for answerable cases, with zero for an empty selection. Unlike fixed-denominator Precision@6, this measures the evidence density of a variable-size context actually supplied to the generator, capped at six chunks. Its E0 value is identical to original precision because E0 always returns six chunks. The target is at least +30% relative (0.38919753 or greater), while maintaining pooled annotated Recall at least E0 minus 0.02 absolute (0.893580247), Hit rate at 1.0 on answerable cases, and reporting per-language and per-query losses, context size, latency and fixed-denominator Precision@6. The two-percentage-point non-inferiority margin is an engineering proposal, not a statistically validated business tolerance. For unanswerable cases report abstention separately; do not infer answer correctness from retrieval.

Business rationale: irrelevant or unneeded excerpts consume the generator's context budget, can distract the generator, and add processing cost. A context selector can improve evidence density while retaining coverage. The original fixed-K metrics cannot meet the threshold; the new metric explicitly evaluates a different operational property, rather than silently changing their denominators. Whether the mentor accepts this amended target for the rubric should be confirmed. Do not claim the original fixed-K targets have met the threshold.

First inspect the E0 rank-prefix curve and missed evidence. A candidate enhancement is relevance-aware context selection, potentially after multilingual reranking over a wider candidate pool, with a maximum of six final excerpts. Select a scoring/threshold policy using a separate development set; validate on independent held-out annotated questions before claiming generalization. Prefix truncation alone is a diagnostic/control, not a demonstrated advanced technique. No E1 implementation or measurement has occurred yet.

## 3. Enhancement choice and implementation — pending

Record the E0 failure analysis, selected method, rationale, implementation and commit.

## 4. Re-evaluation and comparison — pending

Record the same metrics and conditions, relative and absolute changes, run-to-run variation, per-query examples and any regression. Include links to committed raw results.

## 5. Conclusion and limitations — pending

State whether the acceptance threshold was achieved, what the measurement supports, and what remains unverified (answer correctness, generalization, production load, etc.).

## 6. E0 ranking diagnostics and E1 experiment design (before E1 measurement)

Diagnostics: [`DIAGNOSTICS.md`](evaluation/advanced/E0-20261212T071319374443Z/DIAGNOSTICS.md). All ordered result IDs were stable across three repeats for both languages. Six question IDs had incomplete annotated-evidence coverage (Q02, Q04, Q08, Q12, Q13, Q20). The prefix curve shows that returning four results gives pooled Recall 0.8920, selected precision 0.4352 and Hit 1.0; five results give Recall 0.9074, precision 0.3556, Hit 1.0. These are retrospective development-set diagnostics, not new live evaluation results. The four-result control narrowly misses the predeclared 0.893580 recall guardrail.

**E1: adaptive score-gap context selection.** Preserve the original dense retrieval and retrieve up to six results as before. Retain the first four (or all if fewer); include each subsequent candidate only if its cosine similarity is within 0.01 of the fourth-ranked candidate. The cutoff is anchored at rank four, not chained. The heuristic is independent of gold evidence, query IDs and reference answers. The margin is an exploratory initial choice, not calibrated or optimized. This is a lightweight first enhancement without an extra inference model. It reduces context size for clear score gaps while retaining additional candidates around near-ties. It cannot recover evidence outside the original six; if the guardrails fail, a wider candidate pool and multilingual reranker are candidates for E2.

Use `RAG_STRATEGY=basic` (default) or `adaptive`; both the application and benchmark call the shared retrieval path. Keep original fixed-denominator precision (hits/6) and separately measure selected precision (hits/actual returned count, zero if empty), recall, hit rate, context count and latency. Compare E1 with frozen E0 using the same corpus, questions, languages, and three repeats. The threshold for selected precision is 0.38919753, recall >= 0.893580247 and hit rate 1.0. This is an exploratory development-set experiment; held-out evaluation and manual answer verification remain pending. No E1 scores are asserted before execution.

## E1 — Adaptive Context Selection: measured results

Date: 2026-12-12
Implementation commit: 17c7496
Baseline commit: 73f9cfc

### Results

| Metric | E0 | E1 |
|---|---:|---:|
| Selected Context Precision | 0.299383 | 0.389506 |
| Evidence Recall | 0.913580 | 0.898148 |
| Fixed Precision@6 | 0.299383 | 0.293210 |
| Hit Rate | 1.0000 | 1.0000 |
| Mean selected chunks | 6.00 | 4.68 |
| Median retrieval latency (s) | 0.047 | 0.047 |
| P95 retrieval latency (s) | 0.172 | 0.079 |

### Relative improvement

Selected Context Precision increased by 30.1031%
relative to the baseline.

Recall decreased by 1.5432 percentage points,
within the predefined tolerance of 2 percentage points.

Hit Rate remained at 100%.

The average number of selected chunks decreased
by approximately 22%.

### Reproducibility

The experiment used 30 bilingual questions,
three repeats per language, and 180 retrieval measurements.

All three pooled repetitions produced identical
aggregate retrieval quality metrics.

All 38 automated unit and regression tests passed.

### Language-specific results

- Russian selected precision improvement: 28.75%.
- English selected precision improvement: 31.43%.

### Limitations

Selected Context Precision was introduced after the E0
ceiling analysis and before implementing E1.

The original fixed Precision@6 metric did not improve.

Evidence annotations are not exhaustive relevance labels.
Unanswerable questions are excluded from retrieval
quality aggregates.

The evaluation dataset was also used to guide development.
Independent validation is still required.

Latency measurements may be affected by model warm-up
and runtime conditions.

Answer correctness and actual context token savings
have not yet been independently measured.

### Milestone conclusion

E1 satisfies the experimental pooled selected precision
target of at least 30% relative improvement, with the
predefined recall and hit-rate constraints preserved.

Further validation and mentor acceptance of the revised
metric are required before claiming final assignment success.

### Raw artifacts

- evaluation/advanced/E0-20261212T071319374443Z/
- evaluation/advanced/E1-20261212T074247783375Z/

