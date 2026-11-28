CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS meetings (
    id text PRIMARY KEY,
    title text NOT NULL CHECK (length(title) > 0),
    meeting_date date NOT NULL,
    project text NOT NULL,
    department text NOT NULL,
    source_file text NOT NULL,
    participants jsonb NOT NULL DEFAULT '[]'::jsonb,
    CHECK (jsonb_typeof(participants) = 'array')
);
CREATE TABLE IF NOT EXISTS meeting_chunks (
    id text PRIMARY KEY,
    meeting_id text NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    ordinal integer NOT NULL CHECK (ordinal > 0),
    speaker text NOT NULL,
    content text NOT NULL CHECK (length(content) > 0),
    embedding_model text NOT NULL,
    embedding vector(1024) NOT NULL,
    UNIQUE (meeting_id, ordinal)
);
CREATE INDEX IF NOT EXISTS meetings_date_idx ON meetings(meeting_date DESC);
CREATE INDEX IF NOT EXISTS meetings_project_idx ON meetings(project, meeting_date DESC);
CREATE INDEX IF NOT EXISTS meetings_department_idx ON meetings(department, meeting_date DESC);
-- Exact cosine nearest-neighbor search is intentional for the small demo dataset.
-- For large datasets consider an HNSW index using vector_cosine_ops.
