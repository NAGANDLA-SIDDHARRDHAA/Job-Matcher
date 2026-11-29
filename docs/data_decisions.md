# Data decisions (Phase 0)

All numbers below come from running `scripts/audit_data.py` and `scripts/make_sample.py` on
the full postings.csv (123,849 rows). Re-run the scripts to reproduce them.

## Source and mapping
Kaggle "LinkedIn Job Postings 2023-2024", `data/raw/postings.csv`, read with pandas only.
Not committed (`data/` is git-ignored). Mapping (configurable in `COLUMN_MAP` in
`scripts/make_sample.py`): external_id=job_id (text), title, company=company_name, location,
description, posted_at=listed_time, experience_level=formatted_experience_level,
work_type=formatted_work_type. All other columns are ignored.

## What the audit found (full file)
- 123,849 rows, 31 columns. job_id has no duplicates or nulls.
- 4,673 rows duplicate an earlier row on title+company+location+description.
- Missing: company_name 1,719; description 7; title, location, listed_time 0.
- Descriptions: median 3,435 chars, p99 9,959; 149 shorter than 100 chars (7 blank).
- listed_time is epoch milliseconds. See "Known limitations", item 2.
- U+2028 in 22 rows; U+2029 and NBSP in 0 rows. 24 rows contain HTML tags.
- "Job description" at the start of a description: 7,336 rows (89 glued to a capital letter).
- Glued sentence boundaries: ".Capital" in 64,346 rows (52%), ":Capital" in 23,515 rows (19%).
- camelCase terms appear intact: PostgreSQL 334 rows, JavaScript 1,807, FastAPI 28.
- Locations: 8,526 distinct; "City, ST" 105,090 rows; country-only "United States" 8,125.
- The data covers all industries, not only tech.

## Cleaning before sampling
Drop (a) duplicates on title+company+location+description (keep first): 4,673,
(b) blank descriptions: 7, (c) non-blank descriptions shorter than 100 chars: 141.
Total dropped 4,821; 119,028 rows kept.

## Tech flag (frozen regex)
A title is "tech" if it matches `TECH_TITLE_RE` and does not match `TECH_EXCLUDE_RE`
(both constants in `scripts/make_sample.py`, case-insensitive, word boundaries).
Terms: software, developer, programmer analyst, devops, sre, site reliability, full stack,
front end, back end, machine learning, ml engineer, ai engineer, data engineer/scientist/
analyst/architect, cloud engineer/architect, qa engineer/automation/analyst, sdet, python,
java, javascript, typescript, react, node.js, .net, sql, database, cyber security,
information security, software/IT/network/cloud systems engineer, systems administrator,
network engineer, it support, desktop support, help desk, web developer, mobile developer,
android, ios, solutions architect.
Excluded: business developer, content developer, real estate developer, product developer.
Changes from the first draft: dropped bare "systems engineer" and bare "programmer" (kept
"programmer analyst"), added the exclusions, added desktop support, help desk and solutions
architect.
Result on the 119,028 cleaned rows: 8,250 tech rows (6.9%).

`.net` fix: a `\b` cannot sit before a dot, so the first version of the regex missed titles
where ".NET" follows a space or starts the title. 195 cleaned titles contain ".net"; 34 were
not flagged (e.g. ".Net Architect", ".NET Consultant"). That is above the agreed threshold of
about 30, so `.net` now has its own alternative with `(?<!\w)` and all 195 are flagged. The
fix added exactly those 34 rows (8,216 to 8,250). The spot checks below were done before this
fix; the fix only adds .NET titles, so they were not repeated.

Spot checks (hand review by the assistant, estimates only, not a measured precision):
- First draft, 40 random matches: about 4 to 6 looked non-software (Content Developer, Piping
  Systems Engineer, machine-programming "Programmer" titles, hardware Systems Engineer).
- Final regex, 40 random matches: about 1 clear false positive (Retail Front End Supervisor)
  and 2 borderline (Digital Media Data Analyst, Network Planning Engineer).
- "solutions architect" check: 10 random titles that no other term matched. Hand review of
  titles plus a keyword scan of descriptions suggests about 1 to 2 of 10 were not software or
  IT (e.g. "Solutions Architect, Business Consultant"), the rest were IT or pre-sales roles.
  Kept. 263 rows match "solutions architect"; 251 of them matched nothing else.
- No more regex rounds after this.

Known misses (false negatives): functional-IT roles are not flagged, for example Workday HCM
and SAP implementation or functional consultants, and some IT-adjacent titles with no listed
keyword. Tech-skill mentions also appear in descriptions of non-tech titles (4,865 rows
mention python/sql/java/aws/docker/kubernetes), which is fine: they stay in the index as
non-tech rows and are found by search if relevant.

## Sampling (option A)
Sample = all tech rows + a random slice of the non-tech rows up to 20,000 rows,
`random_state=42`. Result: 20,000 rows = 8,250 tech (41.2%) + 11,750 non-tech.
Reproducible: two runs gave identical files (md5 of all four CSVs matched).
Why not tech-only: an all-tech index is unrealistic and makes retrieval look better than it
is. Why not stratify the rest: simplest to explain; the owner chose this.

## Batch A / batch B (incremental update demo)
Splits are stratified by the tech flag, so every batch keeps about the same tech share
(41.2% to 41.3%).
- Batch A (initial load): 18,000 rows (7,425 tech, 41.2%).
- Batch B: 19,100 rows (7,879 tech, 41.3%) =
  16,245 unchanged + 855 edited + 2,000 new.
- Missing from B (in A only): 900 rows (371 tech). Loading B after A should insert 2,000, update 855,
  leave 16,245 unchanged, and (with the stale window set to 0 days) expire 900.
- Edits are synthetic: the sentence " Update: this role now includes a signing bonus." is
  appended to the description of the edited rows. `batch_b_manifest.csv` lists each
  external_id with change = new, edited or missing.

## REFERENCE_DATE
The latest posted_at in the sample: 2024-04-20 (2024-04-20 00:26:28 UTC). Recency in the
reranker is computed against this date, not today's date.

## Known limitations
1. Glued headings with no punctuation, e.g. "ResponsibilitiesUnder", are not fixed. Fixing
   them would need camelCase splitting, which would break PostgreSQL and JavaScript.
2. Narrow date range. The audit shows listed_time covers about four weeks only by one
   outlier row (2024-03-24). Every other row is from 2024-04-05 to 2024-04-20 (about 15 days),
   and most of them (64,169 of 123,849) from 2024-04-18 and 2024-04-19. The sample spans
   2024-04-05 to 2024-04-20. Recency decay will barely separate jobs, so its weight stays small
   and configurable, and eval results should not be used to claim recency works.
3. Tech flag is a title heuristic (see spot checks and known misses).
4. Edited jobs in batch B are synthetic edits, not real changes.
5. About 1% of descriptions keep a glued "Job description" prefix. The normaliser strips the
   prefix only when no letter follows it directly (for example "Job descriptionBuild" stays).
6. A re-run with no changes still takes about 2 minutes (111.6 s on the maintainer's laptop, 95.8 s
   of it preparing rows), because every row is re-normalised and its skills recomputed on every run.
7. Tokenisation (measured on the maintainer's laptop, Postgres 16 'english' config): "C++", "C#" and
   "C" all become the lexeme 'c', so a "C#" query matches C++ and C text and the reverse. ".NET" becomes
   'net'; "ASP.NET" stays 'asp.net', so a ".NET" query does not match text that only says "ASP.NET".
   Node.js, PostgreSQL and FastAPI stay intact; "engineer" stems to 'engin'; a query of only stop words
   gives an empty tsquery (an empty result list, not an error). Not fixed; Phase 6 may show whether it
   matters.
8. Full-text cost grows with the number of matching rows, because ts_rank_cd is computed for every
   match before the top 50 are taken. A first, cold-cache EXPLAIN (ANALYZE) of "python developer" used
   the GIN index (Bitmap Index Scan on jobs_search_tsv_gin), matched 2,188 rows, read 2,477 blocks and
   took 1,072 ms. A warm run has not been measured yet.
9. In hybrid mode, items with equal RRF scores are ordered by id, which is arbitrary. For example, a
   vector-only item and a fulltext-only item at the same rank tie, so a weak vector-only result can
   stay in the top results. Not changed; Phase 6 will measure it.
