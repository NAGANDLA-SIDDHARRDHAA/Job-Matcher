# Job Matching Engine: Project Spec

## Goal
A backend service that matches a candidate to relevant jobs from a large, constantly changing
job index. Full-text and vector search are fused with Reciprocal Rank Fusion, then reranked
using a parsed resume. An evaluation harness measures search quality. This is a portfolio
project for an AI/backend internship (retrieval, ranking, semantic search, LLM structured
outputs, evals, reliability, Docker). The owner must be able to explain every part.

## Tech stack (fixed)
- Python 3.12 (image python:3.12-slim), FastAPI, Pydantic v2, Uvicorn
- PostgreSQL 16 + pgvector (image pgvector/pgvector:pg16)
- psycopg 3, plain SQL, no ORM
- sentence-transformers, model all-MiniLM-L6-v2 (384 dims, local, CPU-only torch)
- LLM API used only for resume parsing: Google Gemini API free tier, model
  gemini-3.5-flash-lite, set by env vars LLM_API_KEY and LLM_MODEL, behind app/llm_client.py.
  Keys live in .env only.
- Docker + docker-compose (app + db), pytest
- Pin dependency versions. If unsure about a version or API, say so and name the docs page.

## Out of scope
Frontend beyond Swagger docs, auth/accounts, click tracking, Kubernetes, fine-tuning, multiple
vector databases, LangChain/LangGraph or any agent framework.

## Dataset
Kaggle "LinkedIn Job Postings 2023-2024", data/raw/postings.csv (about 124k rows, 31 columns).
Not committed to git. Read with pandas only (multi-line quoted fields).
Mapping: external_id=job_id (text), title, company=company_name, location, description,
posted_at=listed_time, optional formatted_experience_level and formatted_work_type.
Ignore other columns. No joins to other CSVs. Mapping is configurable.
To verify (seen in one sample row only): timestamps look like epoch milliseconds; section
boundaries are glued after HTML stripping ("Job descriptionA leading..."); all industries,
not just tech; possible U+2028/U+2029 characters. All postings are from 2023-2024, so recency
uses a configurable REFERENCE_DATE (for example the max posted date in the sample).

## Normalisation rules
Strip HTML and the leading "Job description" boilerplate; replace U+2028, U+2029 and \xa0 with
a space; collapse whitespace; insert a space after sentence punctuation directly followed by a
capital letter; do NOT split camelCase terms (PostgreSQL, JavaScript stay intact); lowercase
only for hashing.

## Database: table jobs
id BIGSERIAL PK; source TEXT, external_id TEXT with UNIQUE (source, external_id); title,
company, location, description TEXT; skills TEXT[] (keyword match against a skills list file,
no LLM); posted_at TIMESTAMPTZ; content_hash TEXT; last_seen_at TIMESTAMPTZ; is_active BOOLEAN
DEFAULT TRUE; embedding vector(384); search_tsv tsvector (title weight A, description weight B).
Indexes: HNSW on embedding (cosine ops), GIN on search_tsv, B-tree on (is_active, posted_at).
Check the pgvector README for current syntax.

## Features
1. Ingestion: normalise, hash (normalised title+company+location+description), upsert on
   (source, external_id), embed ONLY new or changed rows in batches. Update last_seen_at for
   every job seen; after a run mark jobs not seen for N days (config, default 14, 0 for the
   demo) inactive. Print a summary (inserted, updated, unchanged, expired, embedded, timing).
   A second identical run must embed 0 rows.
2. GET /search?q=&mode=vector|fulltext|hybrid&limit=10&offset=0. fulltext: websearch_to_tsquery
   + ts_rank_cd. vector: cosine distance via HNSW. hybrid: top 50 from each, fused by RRF,
   score = sum(1/(k+rank)), k=60 configurable, as a small pure Python function. Active jobs
   only, pagination, report which mode(s) contributed to each result.
3. POST /profile: LLM extracts a Pydantic Profile (target_roles[], skills[], years_experience,
   seniority enum intern/junior/mid/senior, preferred_locations[]). Validate; retry ONCE with
   the validation error appended; then fall back to keyword extraction with
   parsed_by="fallback". llm_client has a timeout and hand-written exponential backoff on
   transient errors only (timeouts, 429, 5xx), never other 4xx.
4. POST /match: build a query from the profile, hybrid retrieval top 50, rerank with a
   transparent weighted score (normalised hybrid score, skill overlap Jaccard, recency decay
   relative to REFERENCE_DATE, location match; weights in config). Return top 10 with score
   breakdown and matched_skills computed by set overlap, not by an LLM.
5. Eval harness (eval/): build_pool.py takes the top 10 of four variants (fulltext, vector,
   hybrid, hybrid+rerank) for 25 queries in queries.yaml (plain and profile-style, including
   exact-term needs such as PostgreSQL and FastAPI, reflecting what the index contains),
   unions and shuffles them into a CSV for the OWNER to label 0/1/2. metrics.py: NDCG@10, MRR,
   Recall@10 from scratch with unit tests. run_eval.py prints a markdown table, writes
   eval/results.md and per-query scores. Document the limitation that pooled labels from one
   labeller can favour the systems that built the pool. The agent must never label results or
   invent metrics.
6. Reliability: GET /health (DB connectivity, embedding model loaded); structured JSON logs
   (request id, endpoint, latency_ms, LLM latency and retries); embedding model loaded once at
   startup and run via run_in_threadpool; env-only config, .env.example committed, .env
   ignored. An LLM outage must not crash /profile or /match.
7. Docker: multi-stage Dockerfile on python:3.12-slim (dependencies before code), compose with
   db (pgvector image, named volume, healthcheck) and app (depends_on db healthy), schema.sql
   applied on first start, ./data mounted as a volume (never COPY data into the image). Loader
   and embedding run in the container.
8. Tests (pytest): RRF (ties, missing items, k); NDCG/MRR/Recall on hand-computed cases;
   content hashing; normalisation (including U+2028 and camelCase terms); ingestion
   idempotency (second run embeds 0); profile parser fallback with a mocked failing LLM client.
   Tests use a tiny fixture in tests/fixtures/ (50-200 rows, ideally synthetic).

## Repository layout
app/ (main.py, config.py, db.py, models.py, ingestion.py, embeddings.py, search.py,
rerank.py, resume_parser.py, llm_client.py, logging_conf.py), eval/ (build_pool.py,
queries.yaml, labels.csv, metrics.py, run_eval.py), scripts/ (audit_data.py, make_sample.py,
load_data.py), sql/schema.sql, docs/ (PROJECT_SPEC.md, data_decisions.md, LEARNING_NOTES.md),
tests/, Dockerfile, docker-compose.yml, requirements.txt, .env.example, .gitignore, README.md

## Phases (stop after each and wait for approval)
0. Data audit and sampling (scripts/audit_data.py, scripts/make_sample.py,
   docs/data_decisions.md). The audit runs on the full file and prints a summary under 80
   lines; details go to data/audit_report.txt. The final sampling strategy is decided after
   the owner sends the audit numbers.
1. Docker, compose, schema, DB connection, /health.
2. Loader, normalisation, hashing, upsert, embedding, stale expiry, idempotency test, batch
   A/B demo.
3. /search: fulltext, vector, hybrid with RRF, pagination.
4. Resume parser, llm_client with retry, /profile.
5. Reranker and /match.
6. Evaluation harness (the owner labels the pool).
7. Logging, error handling, test clean-up, README (architecture diagram, results table, 2-3
   failure cases from the owner's results, limitations), deployment notes for one free host
   (check its Postgres supports pgvector, or run a Postgres container).

## Definition of done
docker compose up works from a clean machine; a second ingestion run embeds 0 rows; all four
search variants are evaluated and eval/results.md holds the owner's measured numbers; an LLM
outage does not crash /profile or /match; all tests pass; README has run instructions, an
architecture diagram, the eval table, 2-3 failure cases with causes, and known limitations.

## Working rules
- One phase at a time, delivered as a zip of new or changed files plus CHANGES.md (files
  changed, verification commands, what was actually run and observed, what could not be run,
  suggested commit message). The owner reviews, branches and commits.
- Never claim a result or metric that was not observed.
- Never include data/, .env, .venv, caches or dataset files in a delivery.
- Append notes to docs/LEARNING_NOTES.md each phase: what was built, trade-offs, the 3 hardest
  interview questions with short answers, and the functions the owner must re-implement from
  memory.