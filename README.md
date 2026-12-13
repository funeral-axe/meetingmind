# MeetingMind V1.1 — Local RAG-based Meeting Intelligence Assistant

## Project idea
MeetingMind helps a manager ask questions about meeting decisions, assigned tasks, responsibilities, deadlines and status changes without rereading every transcript. It is a local, single-user educational prototype for the EPAM/TechOrda Module 3 RAG assignment. The input is an annotated JSON meeting transcript; the output is an answer from Qwen with references to retrieved excerpts. All included company data is fictional.

## Architecture and design

```mermaid
flowchart LR
    A[JSON meeting transcripts] --> B[Ingestion and chunking]
    B --> C[Ollama embedding API / BGE-M3]
    C --> D[(PostgreSQL + pgvector)]
    U[Flask or CLI question] --> E[Question embedding]
    E --> F[Cosine vector search + metadata filters]
    D --> F
    F --> G[Question + retrieved source excerpts]
    U --> G
    G --> H[Local Qwen via Ollama chat API]
    H --> I[Answer + source excerpts]
```

Python separates configuration, dataset parsing, embeddings/chat API access, database access, ingestion, retrieval, and interface. The same embedding model encodes both the text chunks and user question. The database stores original text alongside a 1024-dimensional vector and metadata. PostgreSQL performs exact cosine-distance search with optional project, department and latest-date filters. Qwen receives the original question and selected excerpts in one request; it does not connect to the database, execute SQL, or control tools. The Flask interface uses a local HTML/CSS/JavaScript frontend, JSON REST endpoints and a streaming endpoint. It shows retrieved excerpts and similarity scores and flags missing or invalid source citations. Similarity is not a probability of correctness.

### Data model
- `meetings`: stable ID, title, meeting date, project, department, source filename, and participant names/roles as JSONB.
- `meeting_chunks`: stable source ID, meeting FK, ordinal, speaker, content, embedding model and vector(1024). Deleting a meeting cascades to chunks. Re-indexing replaces that meeting's chunks in a transaction.
- B-tree indexes support date/project/department filters; exact vector search is appropriate for the small dataset. A future large deployment could add an HNSW index.

### Dataset concept
`data/` contains 36 annotated fictional meeting records (132 chunks) for three projects (Atlas, Orion and Nimbus), covering October–November 2026. The corpus includes owners, roles, budgets, deadlines, status updates, conflicting older/newer decisions, proposals not accepted, and facts intentionally absent. Speaker segments are preserved and long text is split into bounded chunks. See `data/README.md` for the data format and how to add a new meeting. No internal EPAM or real employer data is included.

## Requirements
- Windows 10/11 with Docker Desktop (WSL2 backend) or Linux/macOS with Docker and Compose.
- Python 3.11 or 3.12 recommended.
- Recent Ollama installed and running locally, with the BGE-M3 embedding model and Qwen3 chat model. Default model is `qwen3:4b-instruct-2507-q4_K_M`; actual performance depends on CPU/GPU/RAM. Several GB of free disk space are required; use a smaller compatible chat model if necessary.
- First-time installation and model downloads need internet access; inference and database search use local services by default.

## Quick start (Windows PowerShell)
Run these commands from the MeetingMind project directory (the folder containing this README). Install Docker Desktop and Ollama first; start both applications.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d --wait
ollama pull bge-m3
ollama pull qwen3:4b-instruct-2507-q4_K_M
.\.venv\Scripts\python.exe -m meetingmind.ingest
.\.venv\Scripts\python.exe app.py
```

If Python 3.11 is not installed, use `python -m venv .venv` with a supported installed Python. If Ollama is not running, launch it from the Start menu or run `ollama serve` in a separate terminal. If `docker compose up -d --wait` is unavailable, use `docker compose up -d` and check `docker compose ps` until healthy. Open http://127.0.0.1:5000 in the browser.

Linux/macOS: replace the first commands with `cp .env.example .env`, `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`; use `.venv/bin/python` for all Python commands.

### Configuration
Copy `.env.example` once. The database is bound to loopback port 5438 to avoid conflicting with an existing PostgreSQL server. If changing the development password, update both `POSTGRES_PASSWORD` and `DATABASE_URL` before the initial database creation. For an existing Docker volume, changing the environment variable alone does not change the database password. Never commit `.env`, credentials, or real transcripts.

Ollama uses `http://127.0.0.1:11434` by default. Choose another installed chat model with `CHAT_MODEL`. The database dimension is fixed to 1024 for BGE-M3; changing the embedding model requires compatible dimensionality and re-indexing **all** documents (for a different dimensionality, migrate the schema too). The default retrieval count is six, bounded between 1 and 12.

No manual placement of model files is required for the supplied model tags; `ollama pull` handles storage. A custom local GGUF model can be imported via an Ollama Modelfile and configured as `CHAT_MODEL` if desired. Do not commit the weights.

### Index data and inspect the DB

```powershell
.\.venv\Scripts\python.exe -m meetingmind.ingest
docker compose exec db psql -U meetingmind -d meetingmind -c "SELECT count(*) FROM meetings;"
docker compose exec db psql -U meetingmind -d meetingmind -c "SELECT id, vector_dims(embedding) FROM meeting_chunks LIMIT 5;"
```

The SQL schema is `db/schema.sql`. Docker initializes it for a fresh volume and the ingest script applies it idempotently. The ingestion command accepts a directory of JSON files or a single JSON file: `python -m meetingmind.ingest path/to/meeting.json`. Adding/removing files does not automatically synchronize deletions; use a new ID for each meeting, or delete obsolete rows explicitly as an administrator. `docker compose down` stops the DB without erasing data. `docker compose down -v` **deletes** the demo database; only use it intentionally.

### Example questions for the demonstration

| Question | Expected evidence / answer |
|---|---|
| Какая актуальная дата запуска Atlas? | 7 December 2026, M09/M12; previous date 30 November, M01/M09. |
| Кто отвечает за проверку безопасности Atlas и когда срок? | Ирина Ким, 2 December, M10/M12. |
| Какой утвержденный бюджет Orion? | 4,600,000 KZT, M08; older 4,200,000 KZT in M03. |
| Кто отвечает за приемочное тестирование Atlas? | София Пак, 3 December, M09/M12. |
| Когда назначен общий запуск Orion? | No date was assigned, M06/M11. |
| Какой телефон у директора компании? | Not available in the corpus. |

Select the relevant project in the UI. For a question about the last meeting, enable the latest-date option. Do not use that option when comparing decisions across several meetings. The CLI is also available:

```powershell
.\.venv\Scripts\python.exe -m meetingmind.cli "Когда запуск Atlas?" --project Atlas
.\.venv\Scripts\python.exe -m meetingmind.cli "Какие задачи обсуждались?" --project Atlas --latest
```

## V1.1 updates
- The chat uses real Ollama token streaming, forwarded by Flask as server-sent events (`POST /api/ask/stream`). The original JSON endpoint (`POST /api/ask`) and CLI remain compatible. The `sources` event is emitted after embedding + search, before LLM generation. Retrieval and generation wall times are displayed separately. Initial model loading, output filtering and streaming overhead can affect these timings.
- Stop sends a cooperative cancel request (`POST /api/ask/stop`) and aborts the browser fetch. The server closes its upstream response at the next cancellation check; a blocking embedding request, model loading, or HTTP read cannot always be interrupted immediately. Partial answers are marked unvalidated.
- Qwen3 receives `think: false` and `/no_think`. The separate thinking field is ignored and common leaked reasoning preambles / split `<think>` tags are filtered. Untagged arbitrary reasoning cannot be detected perfectly; this must be checked on the installed Ollama version. A generation ending at its token limit or without a final answer is flagged incomplete, not silently treated as success.
- RU/EN controls the UI (default Russian; choice stored in the browser), while responses follow the question language and meeting text remains original. RAG OFF truly bypasses embeddings and SQL retrieval, with a separate no-corpus prompt and no citations. RAG OFF is for demonstration; it does not prove quality by itself.
- The expanded corpus and bilingual question bank (`evaluation/questions.json`) provide baseline evidence for later experiments. See `evaluation/README.md` for the optional live evaluator. No measured quality numbers are claimed before a live run.

## Flask interface
The supplied visual reference is adapted into a three-column dashboard. The meeting and fragment counters, participant directory, project filters, retrieved sources and health checks use live data. Active task and decision counts are deliberately not fabricated: Tasks & Decisions provides evidence-based questions, not a structured task tracker. The assistant answers each question independently; chat history is visible only in the current page and is not sent back to the model. Click a citation to inspect the matching retrieved excerpt. Upload annotated JSON (up to 1 MB, 100 chunks per meeting) via Meetings or the chat attachment; duplicate IDs are refused. Uploaded data is stored in PostgreSQL, not automatically committed as a source file. No authentication, audio transcription, persistent chat history or production deployment is implemented. The Flask development server binds only to localhost. No external fonts or scripts are required.

### Updating an existing installation
Preserve `.env`, `.venv` and the Docker volume. Extract the update into the same project directory, install requirements, and start `python app.py`. Existing vectors remain valid; there is no database migration. For V1.1, run `python -m meetingmind.ingest` once after updating to index all 36 meetings (existing source IDs are replaced idempotently; unrelated uploaded meetings are retained). The supplied default models are unchanged. Default port 5438 matches the tested local setup. Do not run `docker compose down -v`.

## Testing and acceptance

V1.1 expected inventory on a fresh demo database: 36 meetings, 132 vectors, 1024 dimensions. If other meetings were previously uploaded, counts can be higher.


```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m meetingmind.smoke
```

The unit suite validates annotated data, chunking, vector validation, API payloads, parameterized retrieval and grounding logic with mocks. The live smoke test needs a running database, indexed corpus and Ollama. It verifies live connectivity, vector retrieval and a nonempty model response; manually check the answer and citations against the actual excerpts. A test passing with mocks does not establish LLM accuracy.

| Assignment step | Repository evidence |
|---|---|
| 1. Project description | This README |
| 2. Annotated source dataset | `data/*.json`, `data/README.md` |
| 3. Local vector database | `compose.yaml`, `db/schema.sql` |
| 4. Embedding client | `meetingmind/models.py` |
| 5. Database population | `meetingmind/ingest.py`, `dataset.py`, `db.py` |
| 6. LLM client | `meetingmind/models.py` |
| 7. UI | `app.py` and `meetingmind/cli.py` |
| 8. Integrated RAG | `meetingmind/rag.py`, `db.py`, `app.py` |
| 9. Recorded video | Pending: record and add the accessible video link below |

## Limitations and future work
This MVP accepts annotated text, not live audio. Whisper-based transcription, speaker diarization, task extraction into structured tables, exact aggregate task counts, multi-user authorization, and enterprise audit logging are future features. Semantic top-k retrieval is not exhaustive; use authoritative task tables and SQL for complete numerical aggregates. The model can hallucinate or miss a source despite the grounding instructions; show the retrieved excerpts and manually verify consequential answers. The citation checker verifies IDs, not the truth of every claim. The latest-date filter is explicit and depends on the scope selected in the UI. The schema uses one local demo DB user and is not production-ready. Local processing is not a substitute for access controls, consent to record meetings, data retention policies, and organizational approval. Only use synthetic records for a public course repository.

## References
- https://github.com/pgvector/pgvector — PostgreSQL vector storage and search.
- https://docs.ollama.com/api/embed — embeddings API.
- https://docs.ollama.com/api/chat — chat API.
- https://ollama.com/library/bge-m3 — embedding model.
- https://ollama.com/library/qwen3 — chat model.

## Demo video (required before submission)
**Not yet recorded. Replace this line with the shared/public link to your 2–3 minute demonstration after live testing.**

Suggested demonstration: briefly show this README and JSON files; show DB counts and vector dimensions; run the UI; show sources appearing before the final answer, switch RAG OFF for the same company-specific question; ask the updated Atlas deadline question and show cited excerpts; ask about missing data; explain the local architecture and limits. Do not claim live results before running them.


## Video Demonstration

The video demonstrates the MeetingMind application, its architecture, local vector database, embedding model, LLM integration, RAG pipeline, and user interface.

[Watch the MeetingMind RAG Demo on Google Drive](https://drive.google.com/drive/folders/1fvk7RbZH_g1TMdOe_MutQS5Dy5ayKUyj?usp=sharing)

## Module 4 — Advanced RAG

See [research report](ADVANCED_RAG_REPORT.md) and [E2 milestone](evaluation/E2_MILESTONE.md) for the baseline, experiments, results and limitations. The browser offers Basic (dense top-6), Adaptive (score-gap context selection), and Advanced (20 dense candidates, multilingual cross-encoder, adaptive selection). Advanced requires the optional CPU reranker dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-reranker.txt
```

The model downloads into the ignored `models/reranker` directory on first use. The browser defaults to Adaptive; API/CLI requests without an explicit strategy use `RAG_STRATEGY` (default `basic`). Advanced is slower on CPU; the other strategies do not load the reranker. RAG-off bypasses retrieval. To reproduce the measurements in PowerShell, set `$env:RAG_STRATEGY` to `basic`, `adaptive`, or `rerank`, then run `python -m meetingmind.benchmark_advanced --label YOUR-LABEL --repeats 2` with the project virtual environment. For the new-question validation, use `python -m meetingmind.validate_advanced`. See raw reports for exact experiment conditions. All corpus documents are synthetic.
