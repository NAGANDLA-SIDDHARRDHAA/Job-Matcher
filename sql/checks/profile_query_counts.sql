-- How many ACTIVE jobs does full-text search match for each profile entry in eval/queries.yaml,
-- under the three query variants? Read-only. Run:
--   Get-Content sql\checks\profile_query_counts.sql | docker compose exec -T db psql -U jobmatcher -d jobmatcher
-- The query texts below are what app/match.py profile_query() builds for each entry (a test checks this).
-- A = role + first two skills (ANDed), A0 = role only, C = role or skill1 or skill2.
-- Decision rule (fixed before any evaluation, applied to THESE counts only): use A if at least 8 of
-- the 10 entries have at least 10 matches under A, otherwise A0.
WITH q(id, a, a0, c) AS (VALUES
    ('q01', 'Backend Engineer python postgresql', 'Backend Engineer', 'Backend Engineer or python or postgresql'),
    ('q02', 'Data Engineer python sql', 'Data Engineer', 'Data Engineer or python or sql'),
    ('q03', 'Machine Learning Engineer python pytorch', 'Machine Learning Engineer', 'Machine Learning Engineer or python or pytorch'),
    ('q04', 'Android Developer kotlin java', 'Android Developer', 'Android Developer or kotlin or java'),
    ('q05', 'Frontend Developer react typescript', 'Frontend Developer', 'Frontend Developer or react or typescript'),
    ('q06', 'DevOps Engineer aws kubernetes', 'DevOps Engineer', 'DevOps Engineer or aws or kubernetes'),
    ('q07', 'Security Analyst siem', 'Security Analyst', 'Security Analyst or siem'),
    ('q08', 'Full Stack Developer javascript node.js', 'Full Stack Developer', 'Full Stack Developer or javascript or node.js'),
    ('q09', 'Accountant', 'Accountant', 'Accountant'),
    ('q10', 'Data Analyst sql tableau', 'Data Analyst', 'Data Analyst or sql or tableau')
), counts AS (
    SELECT id, a, a0, c,
        (SELECT count(*) FROM jobs WHERE is_active AND search_tsv @@ websearch_to_tsquery('english', a))  AS n_a,
        (SELECT count(*) FROM jobs WHERE is_active AND search_tsv @@ websearch_to_tsquery('english', a0)) AS n_a0,
        (SELECT count(*) FROM jobs WHERE is_active AND search_tsv @@ websearch_to_tsquery('english', c))  AS n_c
    FROM q
)
SELECT id, n_a, n_a0, n_c, a AS query_a FROM counts ORDER BY id;

WITH q(id, a) AS (VALUES
    ('q01', 'Backend Engineer python postgresql'),
    ('q02', 'Data Engineer python sql'),
    ('q03', 'Machine Learning Engineer python pytorch'),
    ('q04', 'Android Developer kotlin java'),
    ('q05', 'Frontend Developer react typescript'),
    ('q06', 'DevOps Engineer aws kubernetes'),
    ('q07', 'Security Analyst siem'),
    ('q08', 'Full Stack Developer javascript node.js'),
    ('q09', 'Accountant'),
    ('q10', 'Data Analyst sql tableau')
), n AS (
    SELECT id, (SELECT count(*) FROM jobs WHERE is_active AND search_tsv @@ websearch_to_tsquery('english', a)) AS n_a FROM q
)
SELECT count(*) FILTER (WHERE n_a >= 10) AS entries_with_at_least_10_under_a,
       count(*) AS entries,
       CASE WHEN count(*) FILTER (WHERE n_a >= 10) >= 8 THEN 'rule says: use A' ELSE 'rule says: use A0' END AS decision
FROM n;
