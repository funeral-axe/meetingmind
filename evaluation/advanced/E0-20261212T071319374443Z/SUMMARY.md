# E0 — retrieval measurements

Commit: `73f9cfc4d3360fd23b3c76e39d2fdb83131ccd20`
Corpus: 36 meetings, 132 chunks; K=6; project filter: False.
Embedding: `bge-m3`. Repeats: 3 per language.

| Condition | Recall@6 | Precision@6 | Hit@6 | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|
| ru | 0.9074 | 0.2963 | 1.0000 | 0.047 | 0.235 |
| en | 0.9198 | 0.3025 | 1.0000 | 0.047 | 0.093 |
| pooled | 0.9136 | 0.2994 | 1.0000 | 0.047 | 0.172 |

Pooled per-repeat metric ranges:

- recall_at_k: 0.9136 to 0.9136
- precision_at_k: 0.2994 to 0.2994
- hit_at_k: 1.0000 to 1.0000

Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.

Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.
