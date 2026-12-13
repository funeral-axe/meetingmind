## 7. Home replication and E2 measured results (2026-12-13)

The home machine is an HP Pavilion with Intel Core i7-7500U (2 cores/4 threads), approximately 16 GB RAM and GTX 1050 (approximately 4 GB VRAM). The multilingual BGE-reranker-v2-m3 INT8 ran via FastEmbed 0.9.1 and ONNX Runtime 1.32.0, CPU, two threads. The existing BGE-M3 embedding model and Qwen model were retained. E2 implementation commit: `f84c542dade6d785435d2227a98bc70a1b43fa1d`. All 46 regression tests passed. A standalone positive/negative document scoring smoke test also passed.

The E0 and E1 home experiments each used three repeats per language. The E2 experiment used two repeats per language because of the limited CPU resources and an earlier interruption; the incomplete run is not counted as a successful experiment. All used the same 36 meetings, 132 chunks, 30 bilingual questions, unrestricted project scope and a six-chunk final budget. The observed per-repeat pooled quality ranges were zero in each completed experiment.

| Metric | E0 Home | E1 Home | E2 Home |
|---|---:|---:|---:|
| Selected Context Precision | 0.299383 | 0.392284 | 0.406790 |
| Annotated Evidence Recall | 0.913580 | 0.898148 | 0.922840 |
| Fixed Precision@6 | 0.299383 | 0.293210 | 0.302469 |
| Hit rate | 1.0000 | 1.0000 | 1.0000 |
| Mean selected chunks | 6.00 | 4.67 | 4.65 |
| Median retrieval latency (s) | 0.117 | 0.188 | 5.523 |
| p95 retrieval latency (s) | 0.359 | 0.375 | 6.406 |

E1 improves selected precision by 31.03% relative to E0 on the home machine, confirming the office result of 30.10%. E2 improves selected precision by 35.88% relative to E0 (+10.74 percentage points), and recall by 0.93 percentage points. E2 improves selected precision by only 3.70% relative to E1, but recovers the lost evidence coverage. Both language-specific E2 gains exceed 30% (RU +35.63%, EN +36.12%). Fixed Precision@6 increases by about 1.03% relative to E0, not 30%. E2 reduces mean selected chunks by about 22.5%; actual token savings are not yet measured.

The reranker restored full annotated evidence coverage for Q13 and Q20 in both languages and Q08 in English. It also improved Q04 in Russian. However, Q14 lost one annotated excerpt in both languages; Q01 lost one in English, and Q23 lost one in both languages compared with E0. No answerable case lost all annotated evidence. These regressions require disclosure and answer-level checks.

E2 median retrieval latency is about 47.2 times E0 and 29.4 times E1 on the home machine. The additional inference cost is substantial. E2 is an optional quality-oriented strategy rather than an unconditional replacement for E1. The lightweight adaptive strategy remains a plausible default for interactive use. No acceleration or end-to-end answer quality improvement has yet been established.

The five completed development experiments (E0/E1 office, E0/E1/E2 home) contain 840 retrieval requests; repetitions and translated variants are not independent samples. The amended selected precision target was defined before E1 implementation but after E0 ceiling analysis. Acceptance of that metric by the mentor is not established. The original fixed-K metrics have not reached +30%.

### Raw artifacts

- [E0 Home](advanced/E0-HOME-20261213T130540519598Z/SUMMARY.md)
- [E1 Home](advanced/E1-HOME-20261213T130636305585Z/SUMMARY.md)
- [E2 Home](advanced/E2-HOME-20261213T134544822324Z/SUMMARY.md)

### New-question validation protocol (before running)

Freeze `evaluation/validation_questions.json`, containing 12 new bilingual answerable cases grounded in existing synthetic meeting excerpts, before running `python -m meetingmind.validate_advanced`. The questions concern facts not directly asked in the original development questions, although some source documents overlap. Run basic, adaptive and rerank on all 24 case-language pairs with the same budget, corpus and settings. Measure the same annotated precision, recall, hit rate, fixed precision and context count, and record latency and serialized context character count. Compare against the basic result on this new set, without tuning the model or thresholds on these questions. Report any negative results. Use one pass because of the CPU constraint, not as evidence of independent repetition. This is post-development validation on new questions in the same synthetic corpus, not independent external or blinded evaluation. Labels are partial, authored from the source excerpts; review them before execution. Abstention and factual answer correctness require separate human checks. No validation results are asserted before execution.
