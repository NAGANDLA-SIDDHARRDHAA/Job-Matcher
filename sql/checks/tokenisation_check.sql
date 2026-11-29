-- How Postgres 'english' full-text search treats tech terms. Read-only, touches no table.
\echo '--- to_tsvector (what is stored/indexed)'
SELECT t AS text, to_tsvector('english', t) AS tsvector
FROM (VALUES ('C++'), ('C#'), ('.NET'), ('ASP.NET'), ('Node.js'), ('PostgreSQL'), ('FastAPI'),
             ('We use C++ and C# with .NET and Node.js')) AS v(t);
\echo '--- websearch_to_tsquery (what a query becomes)'
SELECT q AS query, websearch_to_tsquery('english', q) AS tsquery
FROM (VALUES ('C++'), ('C#'), ('.NET'), ('Node.js'), ('PostgreSQL'), ('FastAPI'),
             ('python backend engineer'), ('the and of')) AS v(q);
\echo '--- does the query match the text? (t = yes)'
SELECT q AS query, d AS document, to_tsvector('english', d) @@ websearch_to_tsquery('english', q) AS matches
FROM (VALUES ('C++', 'We write C++ code'), ('C#', 'We write C# code'), ('.NET', 'Build .NET apps'),
             ('Node.js', 'Build Node.js services'), ('PostgreSQL', 'Tune PostgreSQL'),
             ('FastAPI', 'Build FastAPI services'), ('C++', 'We write C code'),
             ('C#', 'We write C++ code')) AS v(q, d);
