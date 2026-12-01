# Learning notes

## Phase 0: data audit and sampling

### What was built and why
- `scripts/audit_data.py` reads the whole CSV with pandas and measures things the project
  depends on (duplicates, missing values, timestamp unit and range, odd characters, glued text,
  location formats). Why: the brief listed facts seen in one row. Measuring them first avoids
  building the normaliser and the recency score on guesses.
- `scripts/make_sample.py` cleans the data, flags tech titles with a frozen regex, builds a
  20,000-row sample (all tech rows + a random slice of the rest, `random_state=42`) and splits it
  into batch A and batch B. Why a sample: the full file is 493 MB and 124k rows, too slow to
  embed on a laptop CPU for every experiment. Why batches: to test incremental updates (insert,
  update, unchanged, expire) in Phase 2.
- `docs/data_decisions.md` records every decision with the number that justified it.

### Key trade-offs
- Tech + random rest vs tech-only. Tech-only is smaller and denser with relevant jobs, but an
  index with no other industries makes search look better than it would on real data. Mixed
  gives realistic distractors (nursing, retail), but about 59% of the sample is non-tech, so a
  tech query has fewer relevant jobs to find.
- Dedupe before sampling. 4,673 rows were exact duplicates on title+company+location+description.
  Keeping them would put copies in the index, waste embedding time and let one job fill the
  top 10. Cost: rows that look the same but are different postings (same job in two cities with
  the same text, location differs so they stay) are kept, but a repost with an identical location
  is dropped.
- Stratified batch split. Batches A and B are split by the tech flag, so both keep about the same
  tech share (41.2% to 41.3%). Without it, a random split could change the mix and make an
  incremental-update result hard to compare. Only the tech flag is stratified, to keep the code
  simple to explain.
- Title regex for "tech". Simple and easy to explain, but it is a heuristic. It misses
  functional-IT roles (Workday, SAP) and has a few false positives. It is only used to build the
  sample, not for search.

### 3 hardest interview questions
1. "How do you know your sample represents the data?" It does not, on purpose. It over-represents
   tech roles (41% vs 6.9% in the cleaned data) because the project targets tech jobs, and the
   rest is a seeded random slice. Results apply to this mix. Dates are also narrow (all within
   about 15 days), so recency cannot be evaluated.
2. "Why drop duplicates and how did you define a duplicate?" Same title, company, location and
   description. They add no information, cost embedding time and crowd out results. job_id was
   already unique, so the duplicates are reposts, not repeated rows. A near-duplicate with a
   small edit is not removed; the content hash in Phase 2 handles edits.
3. "How do you make the sample reproducible, and how do you test it?" A fixed `random_state=42`
   everywhere, the same input and the same pandas version give identical files. I ran the script
   twice and compared file hashes. A different pandas version might pick different random rows.

### Functions to re-implement from memory
- `is_tech(titles)`: regex match with an exclude regex.
- `take(df, frac)`: stratified random fraction by the tech flag (group, then sample).
- The batch B construction in `main()`: hold out new rows, drop some A rows, edit some, combine.
- The dedup condition: `df.duplicated(subset=[...], keep="first")`.

## Phase 1: Docker, schema, DB connection, /health

### What was built and why
- `docker-compose.yml`: a `db` service (pgvector/pgvector:0.8.7-pg16, named volume, healthcheck)
  and an `app` service that starts only when the database is healthy. Postgres has no published
  port. `POSTGRES_PASSWORD` must be set (compose stops with a message if it is missing).
- `Dockerfile`: two stages. The builder makes a virtualenv (CPU-only torch first, then
  requirements.txt) and downloads the embedding model. The runtime image copies the venv and
  the model, then the app code last, and runs as a non-root user. `HF_HUB_OFFLINE=1` at runtime.
- `sql/schema.sql`: the `jobs` table, the extension, and three indexes. It is mounted into
  `/docker-entrypoint-initdb.d`, so Postgres runs it once, on an empty data volume.
- `app/config.py` (env vars only), `app/db.py` (psycopg 3 pool + `SELECT 1` check),
  `app/embeddings.py` (load the model once), `app/main.py` (lifespan + `GET /health`).
- Why: one command brings up the same environment on any machine, and /health gives every later
  phase a quick way to tell "the service is broken" from "my query is wrong".

### Key trade-offs
- Model baked into the image vs downloaded at first start. Baked: works offline, same model every
  time, but a bigger image and a slow first build. Downloaded: small image, but the first start
  needs internet and can fail.
- Schema through `initdb.d` vs migrations at app start. initdb.d is tiny and easy to explain, but
  it runs only on an empty volume, so a schema change means `docker compose down -v` (data loss).
  Real migrations are the fix once the schema changes often, and are out of scope here.
- `search_tsv` as a generated stored column vs a trigger. Generated: no code to keep in sync, always
  correct. Cost: the expression is fixed in the schema, and `description` must already be the
  normalised text, because the column is built from it.
- 'english' text-search configuration: it stems words ("developers" matches "developer") and drops
  stop words ("the", "and"). Good for prose. Cost: stemming is built for English prose, so it can
  conflate or mangle tech terms (not yet measured on this data), and a query made only of stop
  words matches nothing. Phase 3 must call `websearch_to_tsquery('english', ...)` with
  the SAME configuration, or stems will not line up.
- Connection pool vs one connection per request. A pool reuses connections and bounds how many
  the database sees (min 1, max 5). `check=ConnectionPool.check_connection` drops dead connections.
- Fail fast: if the model cannot load or the DB is unreachable at startup, the app exits instead
  of serving a half-working /health.
- HNSW is created in the schema, before data is loaded. Inserts are a bit slower than building the
  index after a bulk load. At 20k rows that cost is small.

### 3 hardest interview questions
1. "Why a connection pool, and why a plain `def` health endpoint?" A new connection to Postgres
   costs a TCP and auth handshake per request, and unbounded connections can exhaust the server.
   The pool reuses a few. A plain `def` endpoint runs in FastAPI's threadpool, so the blocking
   psycopg call does not stall the event loop.
2. "What does HNSW trade off, and what are m and ef_construction?" HNSW is an approximate nearest
   neighbour graph: faster than scanning every row, but it can miss the true nearest neighbours
   (recall below 100%). `m` is how many links each node keeps; `ef_construction` is how wide the
   build-time search is. Bigger values give better recall and slower builds and larger indexes. I
   use pgvector's defaults (m = 16, ef_construction = 64); `hnsw.ef_search` tunes the query side.
3. "How do you make the container build fast and reproducible?" Dependencies are installed before
   the code is copied, so editing code reuses the cached layers; direct dependencies and the
   database image are pinned; the model is downloaded at build time and the runtime is offline, so a
   restart cannot silently pick up a different model. Limits: transitive dependencies are not
   pinned, and `python:3.12-slim` is a floating tag.

### Files and functions to explain from memory
- `sql/schema.sql`: every column, the generated `search_tsv`, why each index exists.
- `docker-compose.yml`: `healthcheck`, `depends_on: condition: service_healthy`, the named volume,
  and why the password uses `${POSTGRES_PASSWORD:?...}`.
- `Dockerfile`: why two stages, why dependencies before code, why the model is baked in.
- `app/main.py`: the `lifespan` function and the `/health` logic (200 vs 503).
- `app/db.py`: `create_pool` and `check_db`.

## Phase 2: normaliser, hash, skills, loader

### What was built and why
- `app/normalise.py`: ONE function, `normalise_text`, produces the text that is stored in
  `description`, hashed, and embedded. If the three used different cleaning, a row could look
  "changed" to the hash but identical to the embedder (wasted work), or the reverse (stale vectors).
  Title, company and location only get `collapse_ws`. camelCase is never split. Lowercasing happens
  only inside the hash.
- Spacing rules (glued sentences like `firm.Job`): a full stop, `!`, `?` or `:` after 2+ lowercase
  letters and before a Capitalised word gets a space, except when the capitalised word is a dotted
  tech suffix (Js, Net, Io, ...). URLs are masked first. Two extra rules fix `etc).Experience` (after a
  closing bracket) and `skills.A candidate` (a lone A or I). They changed 1,203 and 533 rows of batch A
  respectively (rows that match the rule, counted on the real file). Checked on the real file: the
  counts of Node.Js, ASP.NET, Ph.D., U.S., e.g., i.e., PostgreSQL, JavaScript and .NET did not change.
- `content_hash`: sha256 over title, company, location and description, normalised and lowercased,
  joined with `\x1f` (cannot appear in normalised text, so `("ab","c")` and `("a","bc")` differ).
- `app/ingestion.py`: reads the CSV in chunks of 500, asks the database what it already has
  (`external_id, content_hash, is_active`), classifies each row as new, changed or unchanged from THAT,
  embeds only new and changed rows, and commits one transaction per chunk. `last_seen_at` is the run
  start time, read once from the database. A killed run can simply be started again: committed
  chunks come back as unchanged.
- Expiry: after a full read, `is_active = false` for rows of this source not seen since
  `run_start - stale_days`. It is skipped with `--limit` or when no valid rows were loaded.
- `app/skills.py` + `app/skills.txt`: curated list, no LLM. Ambiguous words (go, c, r, rest, spring,
  lambda, unity, sap, iam, workday, express, swift, rust, scala, spark, plus react and flask) use
  case-sensitive context rules, each tested with one positive and one negative sentence.

### Trade-offs and known limitations
- The embedder reads only the first 256 tokens. On a 1,000-row slice a median description is about
  624 tokens, so 256 tokens covers about 41% of it, and 88.7% of rows are longer than 256. Skills are
  extracted from the FULL text, so skills can come from text the vector never saw.
- Anything in the hash counts as changed: all text fields are rewritten and the row is re-embedded.
  Fields outside the hash (`posted_at`) are NOT updated on unchanged rows. A re-posted job whose text
  is identical keeps its old `posted_at`.
- Skills are recomputed for every row on every run, so a list change applies without re-embedding.
- Context rules favour precision: "Go" in a sentence with no clear technical hint is missed.
- Embedding throughput on CPU is the bottleneck, not the database (see CHANGES.md for numbers).

### 3 hardest interview questions
1. "How do you make a re-run cheap and safe?" Idempotent upsert on UNIQUE (source, external_id), a
   content hash to decide what needs embedding, one commit per chunk so progress survives a crash,
   and classification from a database SELECT instead of `rowcount` (an upsert's rowcount cannot tell
   insert from update).
2. "Why compare against the run start time, not now()?" `now()` per row would make rows in one run
   look different ages, and a slow run could expire rows it had just seen. One timestamp makes the
   run a single logical moment, and `stale_days = 0` then means exactly "not seen in this run".
3. "Why is expiry dangerous and how do you guard it?" A partial file would mark every unseen job
   inactive. So expiry only runs when the whole file was read, never with `--limit`, and never when
   zero valid rows were loaded.

### Functions to re-implement from memory
`normalise_text` (order: strip tags, unescape, strip tags again, collapse whitespace, drop the
"Job description" prefix, add spaces), `_digest`, `process_chunk` (classify, embed, upsert, touch),
`expire_stale` (the UPDATE), `extract_skills` (generic alternation plus context rules).

## Phase 3: GET /search (fulltext, vector, hybrid)

### What was built and why
- `app/search.py`: request model (`SearchParams`), two SQL queries, the pure `rrf()` function, and
  `search()` which ties them together. `app/main.py` only has the thin `/search` endpoint.
- fulltext: `websearch_to_tsquery('english', q)` against `search_tsv`, ordered by `ts_rank_cd`, then id.
  Same `'english'` config as schema.sql, otherwise the stems would not match.
- vector: the query is embedded with the model on `app.state` (collapse_ws only), then ordered by
  `embedding <=> query`. The inner query has only that ORDER BY, so the HNSW index can be used; the
  outer query adds the id tie break.
- hybrid: 50 candidates from each list, fused with Reciprocal Rank Fusion, score = sum of 1/(k+rank),
  k = 60. Pagination happens after fusion. If one list is empty the response says hybrid used the other.
- Plain `def` endpoint: embedding and psycopg block, and FastAPI runs a plain `def` in its threadpool.
- Depth cap: offset + limit must be at most SEARCH_DEPTH (default 50), otherwise 422, in all three
  modes. At most 50 results are reachable per query.
- pgvector settings come from the pgvector README: "Query Options" (`hnsw.ef_search`, default 40),
  "Filtering" (the filter is applied after the index scan) and "Iterative Index Scans"
  (`hnsw.iterative_scan` = strict_order or relaxed_order, from 0.8.0; `hnsw.max_scan_tuples`, default
  20,000). They are applied with `set_config(name, value, true)` inside the request transaction, which is
  the same as `SET LOCAL`, and a failure is raised, not swallowed.

### Trade-offs and known limitations
- RRF uses ranks only, so it ignores how big the score gaps are. That makes it robust and simple, but
  it cannot tell "clearly best" from "barely best". Relevance is not measured until Phase 6.
- `websearch_to_tsquery` ANDs the terms, so long queries return few rows from fulltext. This is an
  expectation to check in the demo, not a measured result yet.
- Scores are not comparable across modes (ts_rank_cd, 1 - cosine distance, RRF value).
- Only about 4.5% of rows are inactive, so the filtered HNSW problem may not be visible at this scale.
- Tokenisation: in my sandbox `C++`, `C#` and `C` all become the lexeme `c`; see data_decisions after
  the maintainer's output is in.
- Vector ties are broken by id only after the index returns its rows.

### 3 hardest interview questions
1. "Why can an HNSW query with WHERE return fewer rows than LIMIT, and how do you fix it?" The index
   returns about `ef_search` candidates first and the filter runs after, so rows can be filtered away.
   Raise `ef_search`, or turn on iterative scans (pgvector 0.8.0+), which keep scanning the index until
   enough rows pass the filter or `max_scan_tuples` is reached. strict_order keeps exact distance order.
2. "How does Reciprocal Rank Fusion work and why use it instead of adding scores?" Each list gives
   1/(k+rank) per item, summed over lists. Scores from full-text and vector search are on different
   scales, so adding them needs normalisation; ranks do not. k damps the advantage of the top ranks.
3. "Why is pagination applied after fusion, and why the depth cap?" Fusion needs the whole candidate
   list. Page 2 of a fused list is not page 2 of each source list. Candidates only go to depth 50, so
   offset + limit beyond it is rejected with 422 rather than silently returning short pages.

### Functions to re-implement from memory
`rrf` (pure, ranks from 1, tie break by id), `check_depth`, `make_snippet`, `apply_hnsw_settings`,
`VECTOR_SQL` (inner ORDER BY only the distance), `search` (the three branches and the fallback note).

## Phase 4: resume to Profile

### What was built and why
`app/llm_client.py` is a small Gemini client over httpx with a hand-written retry loop and one overall time
budget. `app/profile.py` redacts and caps the resume, builds a delimited prompt, validates the answer with
Pydantic, maps skills through the vocabulary, and falls back to heuristics. The endpoint cannot fail because
of the LLM, because a profile with parsed_by="fallback" is a valid answer. Unknown values are null, not guesses.

### Trade-offs
- Exact skill lookup drops unknown terms: precise and explainable, but loses skills not in the vocabulary.
- Redaction by regex is cheap and testable but misses names and addresses.
- One budget for all attempts bounds latency, but a slow-dribbling server can exceed it (httpx timeouts are per operation).
- Fallback heuristics are crude (first lines as roles, "City, ST" for locations) and say so in the note.
- Retrying only transient errors avoids hammering on a bad key, but a 4xx caused by a bad schema is not retried either.

### The 3 hardest interview questions
1. Why retry 429 and 5xx but not 400 or 401? Transient failures can succeed later; client errors will fail
   identically, and retrying a bad key just burns quota. Backoff with jitter avoids synchronised retries.
2. How do you defend against prompt injection in a resume? You cannot fully. Delimit the text, tell the model
   it is data, validate the output against a schema, and keep the model's power low: its output is only
   parsed fields, mapped to a fixed vocabulary, with no tools or actions.
3. Why is null better than "mid" for unknown seniority? A made-up value looks like data and silently
   changes matching. Null forces downstream code to decide, and Phase 5 treats it as no signal.

### Functions to re-implement from memory
`redact` and `prepare_resume` (redact, then cap), `GeminiClient.generate` (the retry loop with Budget and
Retry-After), `parse_response` (every bad shape becomes InvalidOutput), `map_skills`, `_llm_profile`
(one retry with the error appended), `fallback_years`.

## Phase 5: query building, reranking and POST /match

### What was built and why
`profile_query` turns a profile into a short query, because full-text search ANDs terms and a long query
silently empties the full-text list. `hybrid_fuse` is the one retrieval function used by both GET /search and
POST /match. `rerank` is a pure function that re-scores the 50 candidates with four features (hybrid, skills
Jaccard, recency, location) so the same inputs always give the same order and it is easy to unit-test.
Matched skills are a set intersection in code, so the explanation can never be invented by a model.

### Trade-offs
- Normalising RRF by its maximum (2 / (k + 1)) keeps scores comparable across queries; min-max would be
  relative to one candidate list and would blow up tiny differences.
- Short query (A) keeps full-text alive but ignores most of the profile; the OR form (C) widens recall but
  fills the list with weak matches. The default was chosen by a rule fixed before evaluation, not by metrics.
- Weights are untuned guesses, frozen before labelling so evaluation cannot be fitted to them.
- Union of LLM skills and a vocabulary scan raises recall on the text path but can add skills that are only
  mentioned. /profile keeps the LLM-only behaviour.
- years_experience and seniority are not scored: the jobs table has no column to compare them with.

### The 3 hardest interview questions
1. Why does hybrid search sometimes return only vector results, and how did you prevent it? websearch_to_tsquery
   ANDs every term, so a long role-plus-skills query matches no document and RRF has one list. Build a short
   query (role plus two skills), measure the full-text count per query, and report when hybrid fell back
   (the note field).
2. How do you rerank without tuning on your test set? Fix the formula, weights and half-life before labelling,
   state they are guesses, keep all features explainable (raw value and weighted contribution), and report both
   versions if anything changes later.
3. Why a half-life decay anchored to a reference date, not today's date? The postings are a 2024 snapshot;
   with the real clock every job would look years old and recency would be 0 for all. A reference date makes
   the result reproducible and testable.

### Functions to re-implement from memory
`hybrid_norm`, `jaccard`, `recency`, `location_score`, `rerank` (including the sort key), `strip_seniority`,
`query_a` / `query_c`, `hybrid_fuse`, `profile_from_json`.

## Phase 6: evaluation harness

### What was built and why
`eval/runs.py` runs the four variants (fulltext, vector, hybrid, hybrid_rerank) for each of the 20 queries by
calling the production functions, read-only. `eval/build_pool.py` takes the union of the four top-10 lists,
shuffles it with a fixed seed and writes pool.csv with no variant, rank or score, so the labeller cannot see
which system returned an item. The answer key (the runs) goes to runs.json. `eval/metrics.py` has NDCG, MRR and
recall written by hand. `eval/run_eval.py` joins runs.json with labels.csv, refuses to run with unlabelled
items, and writes results.md. It needs no database, so the numbers can be recomputed from two files.

### Trade-offs
- Pooling labels only the union of the top 10s, not the whole index. It is cheap, but items no variant returned
  are never judged, and Recall is relative to the pool.
- One labeller, 20 queries: no inter-annotator check and no significance tests. The results describe this
  sample only.
- NDCG takes its ideal ranking from the whole pool, so a variant is not rewarded for a small list.
- Everything frozen before labelling (weights, k, depth, query rule, queries) so results cannot be tuned on.

### The 3 hardest interview questions
1. Why shuffle the pool? If the file were ordered by variant or rank, the labeller would see which system
   ranks an item first and the labels would be biased towards the earlier items (anchoring). A fixed seed keeps
   the file reproducible, and no variant, rank or score column is written at all.
2. Why NDCG? The labels are graded (0, 1, 2) and position matters. NDCG rewards a label-2 item more than a
   label-1 item (gain 2^label - 1) and rewards it more near the top (discount 1 / log2(i + 1)). Dividing by the
   ideal DCG makes queries with different numbers of relevant items comparable. MRR looks at the first hit only
   and recall ignores order, so they are reported next to it.
3. What is pooling bias? Only items that some system returned get labelled; unlabelled items count as not
   relevant. The systems under test built the pool, so a new system that finds good items outside it would be
   punished, and the systems that built it look better than they are. With one labeller and 20 queries there is
   no way to measure the size of this effect, so no significance claim is made.

### Functions to re-implement from memory
`ndcg_at_k` (with `dcg`), `mrr_at_k`, `recall_at_k`.
