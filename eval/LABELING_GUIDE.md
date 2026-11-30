# Labelling guide (DRAFT, one page)

Judge each (query, job) pair on ROLE AND SKILLS FIT ONLY. Location, recency, company and seniority are NOT
part of relevance. Read the title and the description; label before you see any system's rank or score.
Labels: 0 = not relevant, 1 = partly relevant, 2 = clearly relevant.

## Plain queries (a role, for example "backend engineer")
- 2: the job IS that role (or an obvious title variant) and its duties match. Example: query "data scientist",
  job "Senior Data Scientist, Forecasting". Example: query "backend engineer", job "Back-End Developer (Java)".
- 1: a neighbouring role, or the role is only part of the job. Example: query "backend engineer", job
  "Full Stack Engineer" with mostly server work. Example: query "data scientist", job "Data Analyst" doing
  statistical modelling.
- 0: a different role, even if a word matches. Example: query "backend engineer", job "Sales Engineer".
  Example: query "registered nurse", job "Nurse Staffing Recruiter".

## Profile entries (target_roles + skills)
Relevant means: would this person fit the job by role and skills?
- 2: the job is one of the target roles AND needs most of the listed skills. Example: profile "Backend Engineer
  / python, postgresql", job "Python Backend Engineer, PostgreSQL". Example: profile "Data Analyst / sql,
  tableau", job "Data Analyst: SQL and Tableau dashboards".
- 1: the role matches but the skills barely overlap, or the skills match but the role is adjacent. Example: same
  backend profile, job "Backend Engineer (Go, MySQL)". Example: same profile, job "Data Engineer (Python,
  PostgreSQL)".
- 0: neither the role nor the skills fit. Example: backend profile, job "Registered Nurse". Example: same
  profile, job "Frontend Developer (React only)".
- Ignore the profile's preferred_locations when labelling.

## Exact-term queries (PostgreSQL, FastAPI)
- 2: the job REQUIRES the term: it is in the requirements or the day-to-day duties ("must know PostgreSQL",
  "build APIs with FastAPI"). Example: "Backend Engineer, Python/FastAPI, 3+ years FastAPI". Example:
  "Database Engineer: administer PostgreSQL clusters".
- 1: the term is listed as one option, a nice-to-have, or one tool in a long list. Example: "databases such as
  PostgreSQL, MySQL or Oracle". Example: "FastAPI a plus".
- 0: the term is only mentioned in passing, in company boilerplate, or not at all. Example: a company blurb
  "we are a PostgreSQL shop" for an unrelated role. Example: a job that only says "Python".
Note: titles rarely contain these terms; read the description.

## Rules
- When unsure between two labels, choose the lower one and write a short comment.
- A duplicate posting gets the same label as its twin.
- Do not use rank, score or the system that returned the job as a hint.
