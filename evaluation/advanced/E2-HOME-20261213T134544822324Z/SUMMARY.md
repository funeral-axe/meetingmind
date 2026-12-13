# E2-HOME — retrieval measurements

Commit: `f84c542dade6d785435d2227a98bc70a1b43fa1d`
Corpus: 36 meetings, 132 chunks; K=6; project filter: False.
Embedding: `bge-m3`. Strategy: rerank. Repeats: 2 per language.

| Condition | Recall | Fixed Precision@6 | Hit | Selected precision | Mean chunks | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ru | 0.9198 | 0.3025 | 1.0000 | 0.4019 | 4.63 | 5.547 | 6.406 |
| en | 0.9259 | 0.3025 | 1.0000 | 0.4117 | 4.67 | 5.438 | 6.360 |
| pooled | 0.9228 | 0.3025 | 1.0000 | 0.4068 | 4.65 | 5.523 | 6.406 |

Pooled per-repeat metric ranges:

- recall_at_k: 0.9228 to 0.9228
- precision_at_k: 0.3025 to 0.3025
- hit_at_k: 1.0000 to 1.0000
- selected_precision: 0.4068 to 0.4068

Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.

Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.
