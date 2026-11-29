# Job Matcher

A backend service that matches a candidate to relevant jobs from a large, changing job index.
It combines full-text and vector search, fuses them with Reciprocal Rank Fusion, reranks using
a parsed resume, and includes an evaluation harness that measures search quality.

Status: in progress. See docs/PROJECT_SPEC.md for the full plan.

## Stack
Python 3.12, FastAPI, PostgreSQL 16 + pgvector, sentence-transformers (all-MiniLM-L6-v2),
Docker, pytest.

## Data
This repo does not include the dataset. Download "LinkedIn Job Postings 2023-2024" from Kaggle
(check its license on the Kaggle page) and place postings.csv at data/raw/postings.csv.
The data folder is git-ignored. Sampling steps are documented in docs/data_decisions.md.

## Run
Needs Docker (Docker Desktop on Windows).

```
cp .env.example .env          # then edit .env and set POSTGRES_PASSWORD
docker compose up --build     # first build downloads PyTorch (CPU) and the embedding model
curl http://localhost:8000/health
```
`/health` returns `{"status":"ok","db":true,"model_loaded":true}` (HTTP 503 if the database
or the model is not available). Swagger docs: http://localhost:8000/docs

Open a SQL shell: `docker compose exec db psql -U jobmatcher -d jobmatcher`
Run the tests: `docker compose run --rm app python -m pytest -q`
Stop: `docker compose down` keeps the database. `docker compose down -v` deletes it, and is
needed to re-apply sql/schema.sql or to change POSTGRES_PASSWORD (both only take effect on a
fresh volume). Postgres is not published on a host port.

## Load data (Phase 2)
Needs the sample files in data/sample (see docs/data_decisions.md). The folder is mounted read-only.
```
docker compose run --rm app python scripts/load_data.py data/sample/batch_a.csv
docker compose run --rm app python scripts/load_data.py data/sample/batch_b.csv --stale-days 0
```
Running the same file twice embeds nothing. `--stale-days N` expires jobs not seen for N days
(default 14; 0 means "not seen in this run"). `--limit N` reads only N rows and skips expiry.
Batch A takes minutes on CPU, because every row is embedded.

Measured on the maintainer's Windows laptop (Docker Desktop), not a benchmark for your machine:
- Batch A, first full run: inserted 14,000, unchanged 4,000, embedded 14,000 in 424.3 s (about 33
  rows/s), total 607.9 s. This run resumed an earlier interrupted one, so it is NOT a cold-load time.
- Batch A again: unchanged 18,000, embedded 0, 111.6 s total (95.8 s preparing rows).
- Batch B with `--stale-days 0`: inserted 2,000, updated 855, unchanged 16,245, embedded 2,855
  (61.1 s, about 47 rows/s), expired 900, active 20,000 before expiry and 19,100 after. Run again:
  unchanged 19,100, embedded 0.

## Search (Phase 3)
`GET /search?q=python+developer&mode=hybrid&limit=10&offset=0` (Swagger: http://localhost:8000/docs)
- `q`: 1 to 200 characters after trimming. `mode`: `fulltext`, `vector` or `hybrid` (default hybrid).
  `limit`: 1 to 50. `offset`: 0 or more. Invalid input returns 422.
- Only active jobs are searched. **At most 50 results are reachable per query**: offset + limit must
  be at most `SEARCH_DEPTH` (default 50), otherwise 422.
- Each result has id, external_id, title, company, location, posted_at, skills, a snippet (at most 300
  characters), score, and `modes` (the contributing modes with the rank in each). The response also has
  `requested_mode` and `contributing_modes`; a note says when hybrid used one list only.
- Settings (environment variables; add them to the app `environment:` in docker-compose.yml to change
  them): `SEARCH_DEPTH` (50), `RRF_K` (60), `HNSW_EF_SEARCH` (100), `HNSW_ITERATIVE_SCAN`
  (`strict_order`, or `relaxed_order`, or `off` to not set it; needs pgvector 0.8.0+ when not `off`).
- Relevance has not been measured yet (Phase 6).

Measured on the maintainer's Windows laptop (Docker Desktop, 20,000 jobs), not a benchmark for your machine:
- Latency of 20 requests with curl.exe for "python backend engineer" (includes curl start-up): fulltext
  median 44 ms (max 98 ms), vector median 66 ms (max 121 ms), hybrid median 66 ms (max 105 ms).
- HNSW and the is_active filter (pgvector 0.8.7), row counts only, not recall: at hnsw.ef_search = 100,
  iterative scan off and strict_order both returned 50 rows for all 8 probe queries. In an experiment at
  ef_search = 10, off returned 7 to 11 rows per probe and strict_order returned 50 for all 8. The natural
  vector query used the HNSW index at 20,000 rows.
- Cold-cache EXPLAIN (ANALYZE): vector 148.8 ms; fulltext "python developer" 1,072 ms (2,188 matching rows).

## Profile (Phase 4)

`POST /profile` with `{"text": "<resume>"}` (1 to 20,000 characters after trimming, else 422) returns:
target_roles (max 5), skills (names from the jobs.skills vocabulary), years_experience (0 to 50 or null),
seniority (intern, junior, mid, senior, or null), preferred_locations (max 5), parsed_by ("llm" or
"fallback") and a note. The endpoint never returns 500 because of the LLM: any failure ends in the fallback.

Null means unknown. years_experience and seniority are null when neither the model nor the fallback
can find them; they are never guessed. Consumers (Phase 5 matching) must treat null as "no information":
no filter, no penalty, no score contribution.

Settings (environment): LLM_API_KEY (empty means fallback only, with a warning log), LLM_MODEL
(default gemini-3.5-flash-lite), LLM_BASE_URL (default https://generativelanguage.googleapis.com),
LLM_TIMEOUT 20 s per attempt, LLM_TOTAL_TIMEOUT 45 s for the whole request, LLM_MAX_ATTEMPTS 3,
LLM_MAX_CHARS 12000, LLM_RETRY_AFTER_CAP 10 s. Only timeouts, connection errors, 429 and 5xx are retried
(exponential backoff with full jitter). Other 4xx go straight to the fallback. A Retry-After longer than the
cap or the remaining budget is not waited for. One extra call is allowed when the output is invalid
(no candidates, finishReason other than STOP, empty text, non-JSON, schema errors).

Worst-case latency: about LLM_TOTAL_TIMEOUT (45 s) plus the fallback (milliseconds). Caveat: httpx timeouts
apply per operation (connect, read), not to the whole response, so a server that sends bytes slowly can
exceed the budget. The budget is checked between attempts, not inside one.

Privacy: the text is redacted (emails, phone numbers, URLs and bare domains with common TLDs) and then cut
to LLM_MAX_CHARS before it leaves the machine. Names and street addresses are NOT redacted, and a few
dotted names (for example socket.io) may be treated as domains. Free-tier prompts may be used by Google to
improve its products. Use a synthetic or already redacted resume. Resume text, redacted text and model
output are never logged; only attempt, status and latency are. The API key is sent in the x-goog-api-key
header and is hidden from logs, errors and the settings repr.

Demo resume: docs/examples/resume_synthetic.txt (fictional).
