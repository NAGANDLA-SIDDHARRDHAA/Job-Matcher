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

### Phase 4 measurements (measured on the maintainer's laptop, one sample)

These come from one run on the maintainer's Windows laptop, not from CI. Each number is a single sample.
- pytest in the container: 232 passed, 1 warning (pytest cache permission).
- One real Gemini call with the maintainer's key on docs/examples/resume_synthetic.txt: parsed_by "llm",
  status 200, latency 1,545 ms. target_roles: Senior Backend Engineer, Platform Engineer. skills: aws, docker,
  fastapi, go, kafka, kubernetes, postgresql, python, sql, terraform. years_experience 7.0, seniority senior,
  locations Austin TX and Denver CO. Note: 1 skill term dropped. build_request() worked unchanged.
- Observation: the model returned only terms from the SKILLS line. It did not return django, flask, redis or
  github actions, which are in the vocabulary and appear in the experience bullets. extract_skills on the same
  text would find them.
- Unreachable server (dummy key, LLM_BASE_URL=http://localhost:9): 3 attempts, all connection_error, gaps of
  about 0.17 s and 0.60 s (random backoff), 0.82 s in total, then a fallback profile, HTTP 200.
- Invalid key (the dummy key "dummy" against the real Google API): POST /profile returned HTTP 200 with
  parsed_by "fallback" and the note "Fallback used: the LLM call failed (http_400).". The log shows exactly one
  llm_call line (attempt=1 status=400 latency_ms=231), so there was no retry, then the warning "using the
  fallback". One sample.

## Match (Phase 5)

`POST /match` takes exactly one of `{"text": "<resume>"}` or `{"profile": {...}}` (both or neither is 422),
and an optional `limit` from 1 to 10 (default 10). Profile fields: target_roles (max 5), skills (max 30),
years_experience (optional), seniority (optional), preferred_locations (max 5). A profile needs at least one
target role or one skill that is in the skills vocabulary (unknown skills are dropped and counted in the note).
Lists longer than the cap are cut, with a note. The text path calls the same parser as `POST /profile`
(it never raises; the fallback is used when the LLM fails) and then adds skills found by a plain vocabulary scan
of the redacted text. `/profile` itself is unchanged, so `/profile` and `/match` can return different skills for
the same text. The note says how many skills came from the scan. When the parser fell back, its own skills are
not used (the scan finds the same skills without those taken from URLs).

Pipeline: build a query from the profile, run hybrid retrieval at depth 50 (the same function as
`GET /search`), then rerank the 50 candidates in `app/rerank.py` (a pure function) and return the top `limit`.

Query (default variant A, a setting): role = the first target role without LEADING seniority words (senior,
sr, junior, jr, lead, staff, principal) + the first two skills in the given order, for example
"Backend Engineer python postgresql". websearch_to_tsquery ANDs terms, so a long query would make the full-text
list empty and hybrid silently vector-only. Variants (MATCH_QUERY_VARIANT): A0 = role only; C = "role or skill1 or
skill2". Postgres reads `a b or c` as (a AND b) OR c (observed: `'backend' & 'engin' | 'python' | 'go'`).
Which variant is the default was decided by a rule fixed before any evaluation: A if at least 8 of the 10
profile entries in eval/queries.yaml match at least 10 active jobs by full-text search, otherwise A0
(`sql/checks/profile_query_counts.sql`).

Score: `final = w_hybrid*hybrid + w_skills*jaccard + w_recency*recency + w_location*location`
- hybrid = RRF score / (2 / (k + 1)), the largest possible RRF value with two lists, so it is in [0, 1] and does
  not depend on the other candidates. A job found by one list only is at most 0.5. (Min-max inside the list would
  stretch tiny differences into big ones.)
- jaccard = shared skills / all skills of the profile and the job; 0 if both are empty.
- recency = 0.5 ** (age_days / half_life). Age is whole UTC days between posted_at and REFERENCE_DATE (default
  2024-04-20, never today's date); posted on or after it = 1.0; missing posted_at = 0.
- location: 1.0 same city and state, 0.5 same state, 0.25 job location is exactly "United States" and the
  preference is a US "City, ST", else 0. The best preference counts. No preferred locations = 0 for every job.
  Values such as "Nashville Metropolitan Area" or "New York, United States" never match a "City, ST" preference;
  only identical text matches them. `sql/checks/location_counts.sql` counts the "City, ST" jobs.
- Defaults: w_hybrid 0.50, w_skills 0.30, w_recency 0.10, w_location 0.10, half-life 7 days. They are UNTUNED
  GUESSES, frozen before the evaluation set is labelled. They are not tuned on evaluation results. If they change
  later, both versions will be reported. Weights are env settings (W_HYBRID, W_SKILLS, W_RECENCY, W_LOCATION,
  RECENCY_HALF_LIFE_DAYS, REFERENCE_DATE): non-negative, not all zero, half-life above 0.
- Jaccard values are small (few profile skills against long job skill lists), so the skills term nudges more
  than it dominates.
- Ties: final score, then hybrid rank, then id.
- Known limitation: years_experience and seniority are not used in scoring (the jobs table has no
  experience-level column). A missing profile signal gives 0 for that feature for every job, never a penalty.
- Plain queries (no profile): `profile_from_query(q)` = target_roles [q], skills found in q, no locations.
  Then only skills can differ between jobs (recency and location are equal), so reranking can add little.

Each result has: id, external_id, title, company, location, posted_at, skills, snippet, final_score,
hybrid_rank (before reranking), modes, score_breakdown (raw, weight and contribution per feature),
matched_skills (the sorted intersection, computed in code) and a note. No relevance claim is made here;
relevance is measured in Phase 6.

### Phase 5 measurements (one sample, maintainer's laptop)

These come from one run on the maintainer's Windows laptop with the 19,100-job index. Each number is a single
sample, not a benchmark.
- pytest in the container: 332 passed, 1 skipped, 1 warning (13.81 s). The skip was tests/test_rerank.py:317
  (eval/queries.yaml or the SQL check was not in the container).
- profile_query_counts.sql on the live index (full-text matches for n_a / n_a0 / n_c): q01 23/485/2913,
  q02 632/3711/5840, q03 119/834/2833, q04 42/237/1958, q05 49/329/1132, q06 132/836/2564, q07 34/582/626,
  q08 62/1047/2132, q09 4797/4797/4797, q10 106/1250/3433. All 10 entries have at least 10 matches under A.
  The rule says use A, so MATCH_QUERY_VARIANT stays A.
- location_counts: active_jobs 19100, city_st 15373 (about 80.5%), country_only 1911, missing 0,
  other_forms 1816. Most common other forms: New York City Metropolitan Area 146, New York, United States 135,
  California, United States 91, Austin, Texas Metropolitan Area 65, Texas, United States 65,
  Washington DC-Baltimore Area 64, San Francisco Bay Area 62, Atlanta Metropolitan Area 46,
  Los Angeles Metropolitan Area 44, Dallas-Fort Worth Metroplex 41.
- POST /match with a profile (Senior Backend Engineer and Platform Engineer; python, go, postgresql; Austin TX
  and Denver CO; limit 5): HTTP 200, query "Backend Engineer python go", modes fulltext and vector,
  candidates 100. Top 5 (final_score / hybrid_rank / title / location / matched_skills):
  - 0.516 / 6 / Backend Software Engineer / Los Angeles, CA / go, python
  - 0.434 / 2 / Software Developer (Python/Go) / Plano, TX / go, python
  - 0.424 / 1 / Back End Developer / C# / DeFi / United States / go, python
  - 0.423 / 18 / Software Engineer II / Seattle, WA / go, python
  - 0.420 / 97 / Staff Software Engineer, Backend (Software Delivery) / Austin, TX / go, postgresql, python
  Reranking moved the jobs at hybrid ranks 6, 18 and 97 into the top 5. One sample, no quality claim.
- POST /match with the synthetic resume text (real Gemini call): HTTP 200, parsed_by "llm", query
  "Backend Engineer aws docker", candidates 99. Skills: aws, docker, fastapi, go, kafka, kubernetes,
  postgresql, python, sql, terraform, django, flask, github actions, redis. Note: "1 skill term(s) from the
  model are not in the skills vocabulary and were dropped. 4 skill(s) came from the text scan
  (extract_skills on the redacted text)." Top result "DevOps Engineer with AWS" (0.586, hybrid rank 1).
- text plus profile in one request: 422, "Value error, send exactly one of 'text' or 'profile'".
- Latency of the profile path: one run of 20 requests, mean 42.4 ms per request, including curl.exe start-up
  (one sample, warmed).
- Candidate counts: 100 on the profile path and 99 on the text path, so the full-text and vector top-50 lists
  shared 0 and 1 ids. The cause is not known; the Phase 6 harness stores both depth-50 lists and reports the
  overlap per query (see Evaluation).

## Known limitations

- The /match text path sorts skills alphabetically (the first two go into the query). For the synthetic resume
  the query was "Backend Engineer aws docker", not python or go, and the top hit was a DevOps job. This is
  documented, not changed.
- /profile can return a fallback skill "github" taken from a URL in the contact line (the fallback scans the raw
  text, the /match scan uses the redacted text). /profile is unchanged on purpose.
- years_experience and seniority are not used in scoring.
- Location matching only understands "City, ST" and exactly "United States"; about 19% of jobs use other forms.
- Full-text tokenisation drops C++, C# and C as separate terms (see sql/checks/tokenisation_check.sql).
- Embeddings cover about the first 256 tokens of a description (about 41% of a description on average).

## Evaluation (Phase 6)

The harness compares four variants on the 20 entries of eval/queries.yaml: fulltext, vector, hybrid
(depth 50) and hybrid_rerank (the same 50 candidates, reranked). It imports the production functions and never
writes to the jobs table. The frozen configuration is in eval/FROZEN_CONFIG.md and is printed in results.md.
It runs in the app container (PyYAML is installed from requirements-eval.txt; ./eval is mounted read-write).

1. Build the pool: `docker compose exec app python -m eval.build_pool`. It writes eval/pool.csv (the union of the
   four top-10 lists per query, shuffled with a fixed seed, no variant, rank or score columns) and
   eval/runs.json (the answer key: do not open it until you have finished labelling). It prints the pool size per
   query and how many items 1, 2, 3 or 4 variants returned. It refuses to overwrite pool.csv if eval/labels.csv
   exists, unless you pass --force.
2. Label: copy pool.csv to eval/labels.csv and fill the `label` column with 0, 1 or 2 (optional `comment`),
   following eval/LABELING_GUIDE.md.
3. Run: `docker compose exec app python -m eval.run_eval`. It needs no database. It refuses if any pool item has
   no label in {0, 1, 2} and lists the missing count per query. `--live` also recomputes the runs from the
   database and reports any difference from runs.json. It writes eval/results.md.

Metrics (written from scratch in eval/metrics.py): NDCG@10 with gain 2^label - 1 and the ideal DCG taken from
all labelled items of the query; MRR@10 (first item with label >= 1); Recall@10, which is POOL recall (relevant
items in the top 10 divided by relevant items in the whole pool, not recall over the index). A strict version
counts only label 2 as relevant. A query with no relevant item in its pool is excluded from every mean.

Limitations: the pool is built from the same four systems it then scores, so pooled labels from one labeller
can favour them; 20 queries are too few for significance claims, and none are made.
