# Baseline evaluation (V1.1)

`questions.json` contains 30 synthetic cases (each with Russian and English wording, a human-authored expected answer, category, project scope, and a list of annotated evidence IDs). Three cases are deliberately unanswerable. Evidence IDs include alternative supporting excerpts and some historical evidence; they are useful annotations, not exhaustive relevance judgments. Expected answers must be checked against the corpus, not copied into model context.

Run from the repository root after indexing:

```powershell
.\.venv\Scripts\python.exe -m meetingmind.evaluate
.\.venv\Scripts\python.exe -m meetingmind.evaluate --language en
.\.venv\Scripts\python.exe -m meetingmind.evaluate --compare --limit 5
```

The first command measures retrieval only (embedding + SQL wall time, hit@K, precision and recall against the annotated IDs). Unanswerable cases are excluded from the aggregate retrieval metrics, not counted as correct or incorrect. `--project-filter` supplies the known project metadata; omit it to measure unrestricted retrieval. `--answers` records model responses for manual review; `--compare` also records RAG OFF responses. These are separate requests, so timing can vary because of model warm-up. Local output is written to `evaluation/results.local.json` (overwritten on each run; use `--output` for a separate file). The evaluation does not assign automatic truth scores. Inspect the answers, exact dates, names, numbers and citations and record a consistent human judgment. Citation ID validation alone does not establish factual correctness. RAG OFF has a separate prompt that explicitly says company knowledge is unavailable; this is a product demonstration, not a controlled ablation of retrieval alone.

No measured scores are included in the repository until a live run is performed. Advanced RAG research (reranking, hybrid search, alternative chunking) is intentionally deferred.
