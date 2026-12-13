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

## E0-HOME and E1-HOME — replication (2026-12-13)

On HP Pavilion (Core i7-7500U, 2 cores/4 threads, 15.9 GiB RAM, GTX 1050 approximately 4 GiB), the same 36 meetings and 132 chunks were reindexed using the same BGE-M3 model ID; 38 tests passed. Three repeats in each language, 180 retrieval requests per strategy, commit `ce67ad7`.

| Metric | E0-HOME | E1-HOME |
|---|---:|---:|
| Selected context precision | 0.2994 | 0.3923 |
| Evidence recall | 0.9136 | 0.8981 |
| Fixed precision@6 | 0.2994 | 0.2932 |
| Hit rate | 1.0000 | 1.0000 |
| Mean chunks | 6.00 | 4.67 |
| Median latency (s) | 0.117 | 0.188 |
| p95 latency (s) | 0.359 | 0.375 |

The relative pooled selected-context precision improvement is approximately 31.03%; recall remains within the proposed 2-point tolerance, and hit rate is unchanged. All pooled quality metrics were stable across repeats. E1 is slower in median retrieval time here; no latency improvement is claimed. Slightly different selected precision across machines despite identical recall and fixed precision suggests boundary sensitivity, but the exact cause is not established. Same development questions, not independent validation.

- [E0-HOME](evaluation/advanced/E0-HOME-20261213T130540519598Z/SUMMARY.md)
- [E1-HOME](evaluation/advanced/E1-HOME-20261213T130636305585Z/SUMMARY.md)

## E2 — cross-encoder reranking: experiment design (before measurement)

E1 only selects a prefix of the six original candidates and cannot recover evidence outside that set. E2 tests whether a larger dense candidate pool and joint question-document scoring improve evidence coverage and context density. Use 20 dense candidates (or fewer within explicit filters), BAAI/bge-reranker-v2-m3-int8 via FastEmbed 0.9.1 and ONNX Runtime 1.32.0 on CPU, two threads, batch size two. Score query plus excerpt with meeting title, date, project, department and speaker. Sort logits descending, preserve dense order for ties, cap at six, and keep the first four plus near-ties within 0.5 logits of the fourth. If fewer than four are available, keep all. This initial logit margin is an exploratory heuristic, not a probability or a cosine threshold; it is not selected using E2 results. Keep the original dense similarity separately. No gold labels enter retrieval; no silent fallback on invalid scores. No reindexing or generator changes.

The optional `rerank_fixed` strategy returns up to six reranked excerpts without adaptive selection, for an ablation if needed. `basic` and `adaptive` retain their original behavior. Both the application and evaluator use the shared retrieval path. The database explicit candidate limit increases to 50; the default final TOP_K remains six. Benchmark E2 with the same questions, scope, K, and three repeats per language; a fixed dummy cross-encoder pair warms each evaluation process before measured queries. Cold initialization is excluded from latency and must be reported separately if measured. Preserve raw metrics and record any losses. Keep the E1 guardrails and compare against the home E0/E1 results. E2 is an exploratory candidate, not automatically the final strategy.

Installation and a two-document CPU sanity check succeeded: the relevant English Atlas security excerpt scored 1.509801, unrelated weather scored -11.019473. This confirms inference only, not quality on the benchmark. E2 results and held-out validation are pending.


See [Home replication, E2 results and validation protocol](evaluation/E2_MILESTONE.md).

## 7. New-question validation and final retrieval conclusion (2026-12-13)

Validation commit: `21443368906a6d4249cf51ed9fdf3e761a3dfed1`. Dataset: [validation_questions.json](evaluation/validation_questions.json). Raw results: [validation run](evaluation/advanced/VALIDATION-20261213T143937154907Z/SUMMARY.md).

The 12 new answerable bilingual question IDs were frozen after E2 development and evaluated without changing the retrieval parameters. One pass per language and strategy (72 requests), same synthetic corpus and unrestricted scope.

| Metric | Basic E0 | Adaptive E1 | Rerank E2 |
|---|---:|---:|---:|
| Selected context precision | 0.1806 | 0.2049 | 0.2549 |
| Evidence recall | 0.9583 | 0.9167 | 1.0000 |
| Fixed precision@6 | 0.1806 | 0.1667 | 0.1944 |
| Hit rate | 1.0000 | 1.0000 | 1.0000 |
| Mean chunks | 6.00 | 5.00 | 4.75 |
| Mean serialized context characters | 3123.3 | 2604.4 | 2503.4 |
| Median search (s) | 0.079 | 0.078 | 6.156 |
| Relative selected precision gain | 0% | 13.46% | 41.15% |

E2 recovered all annotated evidence in the validation cases, including V01, where both E0 and E1 missed one of two sources. E1 lost one annotated source for V11 in both languages relative to E0; E2 recovered it. E2 reduced serialized context length by approximately 19.85%; characters are not token counts. The primary development benchmark showed +35.88% selected context precision and recall 0.9228 vs 0.9136, while fixed precision@6 improved only slightly. E2 used two repeats per language rather than three due to laptop stability; the two completed pooled quality measurements agreed. The interrupted E2 attempt is not counted as a completed run. There are 840 completed development retrieval requests and 72 validation requests; repeated runs and translated questions are not independent observations.

E2 meets the amended selected-context precision threshold and recall/hit guardrails on both question sets, but not the original fixed-K 30% target. The threshold applies to annotated evidence density, not end-to-end answer correctness. The mentor must assess acceptance of the amended metric. Validation is new-question evaluation on the same synthetic corpus, with non-exhaustive evidence labels and a single pass; independent external evaluation, broader workloads and calibrated relevance remain future work. E2 incurs substantial CPU latency (5.523 s median on development questions at home versus 0.117 s E0). Offer E1 as the fast everyday option and E2 as a deliberate quality-oriented option rather than asserting E2 is universally superior. No tuning is performed against the new validation set. Answer factuality and abstention require manual checks separately.

## 8. Demonstration interface

The browser explicitly chooses Basic, Adaptive or Advanced RAG per request; RAG-off remains available. Backend requests without a strategy preserve the existing environment-based behavior. The selected strategy is forwarded to the same retrieval function used by the benchmark, without changing process-wide environment variables. Dense cosine scores and cross-encoder logits are displayed separately. UI verification and manual answer review must be recorded after running the final local tests.

## 9. Manual end-to-end review and grounding hardening (2026-12-13)

Before the grounding fix, five Russian questions were run in the UI under each of the three strategies (15 answers). The first-run Nimbus restore (117/120, three retries), general Orion launch (not scheduled), and Atlas security owner/deadline (Irina Kim, 2 December) were factually correct in all modes. All three salary answers abstained, but Advanced included unintended Chinese text. For the non-existent Vega project, Basic and Adaptive abstained, whereas Advanced incorrectly attributed Orion's 4,600,000 KZT budget to Vega using M08-001. Thus 14/15 answers were factually acceptable in this small manual check; this is not an estimate of general answer accuracy. The first three questions were tested with 6/4/4, 6/4/5 and 6/5/4 selected chunks respectively (Basic/Adaptive/Advanced). The Basic run for the first question included cold-start effects; UI timings are not a controlled speed benchmark. Citation presence alone did not detect the wrong-entity answer; no-citation warnings on correct abstentions are a known limitation.

A separate generation-stage guard now checks explicit capitalized Latin project identifiers following the English or Russian word for project against retrieved project metadata. If any such requested identifier has no matching retrieved project, the system returns the existing no-matching-evidence response without invoking the generator. It is not general entity extraction, semantic claim verification, or a calibrated abstention classifier. A conservative system instruction emphasizes matching the entity, abstaining when evidence is insufficient, and keeping the answer in the question language. Language leakage is not guaranteed to be eliminated. Retrieval rankings, selection, and benchmark code are unchanged; the reported E0/E1/E2 metrics describe retrieval before this generation guard. Manual post-fix verification is pending.

## Final regression verification - 2026-12-13
All 57 automated tests passed. Live Advanced RAG checks confirmed abstention for unknown projects Vega and Aurora without LLM generation, the correct Orion budget of KZT 4,600,000, and abstention for the unavailable salary information. No language leakage was observed in the repeated salary test. These targeted checks do not guarantee general hallucination prevention. Retrieval benchmark results remain unchanged.

## Final regression verification - 2026-12-13
All 57 automated tests passed. Live Advanced RAG checks confirmed abstention for unknown projects Vega and Aurora without LLM generation, the correct Orion budget of KZT 4,600,000, and abstention for the unavailable salary information. No language leakage was observed in the repeated salary test. These targeted checks do not guarantee general hallucination prevention. Retrieval benchmark results remain unchanged.
