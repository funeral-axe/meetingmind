# E0-HOME — retrieval measurements

Commit: `ce67ad718c7d6adf864fa33f18b5ce78131f39bd`
Corpus: 36 meetings, 132 chunks; K=6; project filter: False.
Embedding: `bge-m3`. Strategy: basic. Repeats: 3 per language.

| Condition | Recall | Fixed Precision@6 | Hit | Selected precision | Mean chunks | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ru | 0.9074 | 0.2963 | 1.0000 | 0.2963 | 6.00 | 0.125 | 0.359 |
| en | 0.9198 | 0.3025 | 1.0000 | 0.3025 | 6.00 | 0.110 | 0.390 |
| pooled | 0.9136 | 0.2994 | 1.0000 | 0.2994 | 6.00 | 0.117 | 0.359 |

Pooled per-repeat metric ranges:

- recall_at_k: 0.9136 to 0.9136
- precision_at_k: 0.2994 to 0.2994
- hit_at_k: 1.0000 to 1.0000
- selected_precision: 0.2994 to 0.2994

Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.

Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.
