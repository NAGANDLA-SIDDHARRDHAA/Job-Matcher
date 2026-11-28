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
