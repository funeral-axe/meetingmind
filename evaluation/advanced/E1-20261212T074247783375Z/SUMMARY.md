# E1 — retrieval measurements

Commit: `17c74960bc3f5ca7ab00e885848368a789d39269`
Corpus: 36 meetings, 132 chunks; K=6; project filter: False.
Embedding: `bge-m3`. Strategy: adaptive. Repeats: 3 per language.

| Condition | Recall | Fixed Precision@6 | Hit | Selected precision | Mean chunks | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ru | 0.8889 | 0.2901 | 1.0000 | 0.3815 | 4.73 | 0.047 | 0.079 |
| en | 0.9074 | 0.2963 | 1.0000 | 0.3975 | 4.63 | 0.062 | 0.093 |
| pooled | 0.8981 | 0.2932 | 1.0000 | 0.3895 | 4.68 | 0.047 | 0.079 |

Pooled per-repeat metric ranges:

- recall_at_k: 0.8981 to 0.8981
- precision_at_k: 0.2932 to 0.2932
- hit_at_k: 1.0000 to 1.0000
- selected_precision: 0.3895 to 0.3895

Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.

Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.
