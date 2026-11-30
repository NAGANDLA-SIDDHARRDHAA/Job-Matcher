# Frozen configuration (before labelling)

Everything below is fixed BEFORE the evaluation set is labelled and is not changed based on evaluation results.
Tag the commit when you accept the Phase 5 delivery. If something changes later, report both versions.

| Item | Frozen value | Where |
|---|---|---|
| Rerank weights | w_hybrid 0.50, w_skills 0.30, w_recency 0.10, w_location 0.10 (untuned guesses) | app/config.py |
| Recency half-life | 7 days | app/config.py |
| Reference date | 2024-04-20 | app/config.py |
| RRF k | 60 | app/config.py |
| Candidate (search) depth | 50 | app/config.py |
| hybrid normalisation | RRF / (2 / (k + 1)) | app/rerank.py |
| Location rule | 1.0 same city and state, 0.5 same state, 0.25 "United States" job with a US "City, ST" preference, else 0 | app/rerank.py |
| profile_query rule | role = first target role without leading seniority words (senior, sr, junior, jr, lead, staff, principal); skills = first two in the given order; text = role + skills | app/match.py |
| Query variant | A, unless sql/checks/profile_query_counts.sql says A0 (rule: A if at least 8 of 10 entries have at least 10 full-text matches, else A0). Counts and decision, measured on the live index (19,100 active jobs): n_a for q01..q10 = 23, 632, 119, 42, 49, 132, 34, 62, 4797, 106; 10 of 10 entries have at least 10 matches under A; decision: rule says use A. | MATCH_QUERY_VARIANT |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 | app/config.py |
| Embedding text | title + ". " + company + ". " + normalised description, joined with ". " (empty parts skipped) | app/embeddings.py |
| Embedding token limit | 256 tokens (the model truncates; about 41% of a description is covered on average) | model setting |
| Full-text config | 'english', websearch_to_tsquery, title weight A, description weight B | sql/schema.sql |
| HNSW settings | hnsw.ef_search 100, iterative scan strict_order | app/config.py |
| Evaluation queries | eval/queries.yaml (20 entries) | eval/queries.yaml |
| Labelling guide | eval/LABELING_GUIDE.md | eval/LABELING_GUIDE.md |
| Index | batch A + B, 19,100 active jobs | data/sample |
