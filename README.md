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
The data folder is git-ignored. Sampling steps are documented in docs/data_decisions.md once
Phase 0 is done.

## Run
Coming after Phase 1.