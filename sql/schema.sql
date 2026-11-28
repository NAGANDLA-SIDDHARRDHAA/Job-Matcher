-- Applied once, on the first start of the db container (empty data volume only).
-- To re-apply after a change: docker compose down -v  (this DELETES the database volume).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE jobs (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT        NOT NULL,
    external_id  TEXT        NOT NULL,
    title        TEXT        NOT NULL,
    company      TEXT,
    location     TEXT,
    -- description MUST hold the NORMALISED text (HTML stripped, whitespace collapsed, glued
    -- sentences spaced; see docs/data_decisions.md). search_tsv below is generated from this
    -- column, so loading raw text here would make full-text search index the raw text.
    -- The ingestion code (Phase 2) must write normalised text only.
    description  TEXT        NOT NULL,
    skills       TEXT[],
    posted_at    TIMESTAMPTZ,
    content_hash TEXT,
    last_seen_at TIMESTAMPTZ,
    is_active    BOOLEAN     NOT NULL DEFAULT TRUE,
    embedding    vector(384),
    -- Full-text vector: title weight A, description weight B. The 'english' config does
    -- stemming and drops stop words. Phase 3 queries must use the SAME config in
    -- websearch_to_tsquery('english', ...), otherwise terms will not match.
    search_tsv   tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(description, '')), 'B')
    ) STORED,
    UNIQUE (source, external_id)
);

-- Vector search (cosine distance). pgvector defaults: m = 16, ef_construction = 64.
CREATE INDEX jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);
-- Full-text search.
CREATE INDEX jobs_search_tsv_gin ON jobs USING gin (search_tsv);
-- "Active jobs, newest first" filters.
CREATE INDEX jobs_active_posted ON jobs (is_active, posted_at);
