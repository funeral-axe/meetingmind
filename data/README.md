# Synthetic dataset (V1.1)

All 36 meetings are fictional, created for the TechOrda RAG exercise. Names, dates, budgets and projects are invented. M01–M12 are unchanged from V1. M13–M36 add more detailed multi-speaker minutes across Atlas (request portal), Orion (sales pilot) and Nimbus (archive migration). Dates span October–November 2026. The baseline chunker produces 132 chunks; the earlier 36 IDs remain stable. Each JSON file has a stable meeting ID, title, ISO date, project, department, annotated participants (name and role), and speaker-tagged text segments. Original files are retained separately from embeddings.

Scenarios include overlapping vocabulary between projects, different security owners, historical vs current budgets and deadlines, tentative proposals, partial vs completed tasks, distracting operational details, and deliberately missing information. The corpus is richer but remains small and synthetic; it does not establish production-scale performance. See `evaluation/questions.json` for evidence labels and expected answers; do not ingest evaluation files.

To add a meeting, copy the JSON structure, use a new ID, and run `python -m meetingmind.ingest path/to/meeting.json`. Reusing an ID replaces its chunks atomically. Real transcripts require permission, speaker verification, and safe handling.
