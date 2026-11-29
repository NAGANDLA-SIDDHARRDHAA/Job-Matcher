-- Does the is_active filter still give 50 rows from the HNSW index?
-- For 8 existing rows (pseudo-random pick, fixed by md5) use their embedding as the query vector
-- and count the rows returned by "WHERE is_active ORDER BY embedding <=> vector LIMIT 50".
-- Run inside a transaction so every SET LOCAL is undone. A new psql session starts with iterative
-- scan off (the default), so the "OFF" blocks simply do not set it. Needs pgvector 0.8.0 or later for
-- hnsw.iterative_scan.

\echo '=== A. Natural plan, iterative scan OFF (default), ef_search = 100'
BEGIN;
SET LOCAL hnsw.ef_search = 100;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;

\echo '=== B. Natural plan, iterative scan strict_order, ef_search = 100'
BEGIN;
SET LOCAL hnsw.ef_search = 100;
SET LOCAL hnsw.iterative_scan = strict_order;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;

\echo '=== C. EXPERIMENT (not the app setting): ef_search = 10 makes the effect visible'
\echo '--- C1: iterative scan OFF (expect fewer than 50 rows if the index is used)'
BEGIN;
SET LOCAL hnsw.ef_search = 10;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;
\echo '--- C2: strict_order (expect 50 rows)'
BEGIN;
SET LOCAL hnsw.ef_search = 10;
SET LOCAL hnsw.iterative_scan = strict_order;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;

\echo '=== D. Which plan does the natural query use? (index scan vs seq scan)'
BEGIN;
SET LOCAL hnsw.ef_search = 100;
EXPLAIN SELECT id FROM jobs WHERE is_active ORDER BY embedding <=> (SELECT embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY id LIMIT 1) LIMIT 50;
COMMIT;
\echo 'NOTE: if D shows a Seq Scan, the planner is not using HNSW at this table size and A to C'
\echo 'say nothing about the index. EXPERIMENT E repeats C with enable_seqscan = off to force the index.'

\echo '=== E. EXPERIMENT: force the index with enable_seqscan = off (not an app setting)'
\echo '--- E1: OFF'
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL hnsw.ef_search = 10;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;
\echo '--- E2: strict_order'
BEGIN;
SET LOCAL enable_seqscan = off;
SET LOCAL hnsw.ef_search = 10;
SET LOCAL hnsw.iterative_scan = strict_order;
SELECT p.id AS probe_id, (SELECT count(*) FROM (
         SELECT j.id FROM jobs j WHERE j.is_active ORDER BY j.embedding <=> p.embedding LIMIT 50) x) AS rows_returned
FROM (SELECT id, embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY md5(id::text) LIMIT 8) p ORDER BY p.id;
COMMIT;
