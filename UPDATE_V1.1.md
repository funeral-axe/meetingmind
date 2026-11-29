# MeetingMind V1.1 — Windows update

1. Stop Flask with Ctrl+C. Preserve `.env`, `.venv`, Docker volume and your Git history. Extract the archive into the existing project root (the folder containing `app.py`); allow overwriting source files. No `.env`, database or model weights are included. Keep Docker Desktop and Ollama running.
2. From the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
docker compose up -d --wait
.\.venv\Scripts\python.exe -m meetingmind.ingest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m meetingmind.smoke
.\.venv\Scripts\python.exe app.py
```

Expected corpus: 36 meetings, 132 chunks. Existing user-uploaded meetings can increase the count. No need to pull the models again. Open http://127.0.0.1:5000 and press Ctrl+F5 if the old JS is cached.

3. Ask `Кто отвечает за проверку безопасности Atlas?` with RAG ON. The expected answer is Ирина Ким; citations M05-001, M10-001 or M12-004 support it. Check the actual source text, not only the ID. Try the same question with RAG OFF (no sources and a statement that the company facts cannot be verified), then test Stop during a longer request, and switch RU/EN. If output is incomplete, inspect the server and verify Qwen's actual response before recording the video.
4. Optional benchmark: `.\.venv\Scripts\python.exe -m meetingmind.evaluate`. Add `--compare --limit 5` to record both kinds of answers for human review. See evaluation/README.md.
5. Only commit source, synthetic data and docs. Never commit .env, local evaluation outputs or private recordings. No remote commit has been performed by this archive.
