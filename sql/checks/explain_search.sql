-- EXPLAIN (ANALYZE) for the two search queries. The vector query uses the embedding of one existing
-- row as a stand-in for a query vector (the app passes the real query embedding).
-- ANALYZE really runs the queries (read-only here). At 20,000 rows the planner may choose a
-- sequential scan; that is a valid result, not an error. Look for "Index Scan using
-- jobs_embedding_hnsw" and "Bitmap Index Scan on jobs_search_tsv_gin".
\echo '=== fulltext (GIN index jobs_search_tsv_gin?)'
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, ts_rank_cd(search_tsv, query) AS score
FROM jobs, websearch_to_tsquery('english', 'python developer') AS query
WHERE is_active AND search_tsv @@ query
ORDER BY score DESC, id LIMIT 50;

\echo '=== vector (HNSW index jobs_embedding_hnsw?)'
BEGIN;
SET LOCAL hnsw.ef_search = 100;
EXPLAIN (ANALYZE, BUFFERS)
SELECT id, 1 - (embedding <=> (SELECT embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY id LIMIT 1)) AS score
FROM jobs
WHERE is_active AND embedding IS NOT NULL
ORDER BY embedding <=> (SELECT embedding FROM jobs WHERE embedding IS NOT NULL ORDER BY id LIMIT 1)
LIMIT 50;
COMMIT;
