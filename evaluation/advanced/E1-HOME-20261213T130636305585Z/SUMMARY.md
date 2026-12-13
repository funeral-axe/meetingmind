# E1-HOME — retrieval measurements

Commit: `ce67ad718c7d6adf864fa33f18b5ce78131f39bd`
Corpus: 36 meetings, 132 chunks; K=6; project filter: False.
Embedding: `bge-m3`. Strategy: adaptive. Repeats: 3 per language.

| Condition | Recall | Fixed Precision@6 | Hit | Selected precision | Mean chunks | Median search (s) | p95 search (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ru | 0.8889 | 0.2901 | 1.0000 | 0.3815 | 4.73 | 0.297 | 0.390 |
| en | 0.9074 | 0.2963 | 1.0000 | 0.4031 | 4.60 | 0.125 | 0.360 |
| pooled | 0.8981 | 0.2932 | 1.0000 | 0.3923 | 4.67 | 0.188 | 0.375 |

Pooled per-repeat metric ranges:

- recall_at_k: 0.8981 to 0.8981
- precision_at_k: 0.2932 to 0.2932
- hit_at_k: 1.0000 to 1.0000
- selected_precision: 0.3923 to 0.3923

Metrics are against annotated evidence IDs. Unanswerable queries are excluded from retrieval quality aggregates but included in latency. No automatic answer accuracy is asserted.

Raw runs and metadata are stored alongside this report. Repetitions are not independent query samples.
