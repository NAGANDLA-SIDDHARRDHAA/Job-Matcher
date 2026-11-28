"""Phase 0: build a reproducible ~20k-row sample and the batch A / batch B demo files.

Usage (from the repo root):
    python scripts/make_sample.py [--input data/raw/postings.csv] [--out-dir data/sample]

Needs only pandas. Everything is written under data/ (git-ignored). Prints a short summary
(under 80 lines) and writes the same numbers to data/sample/sample_summary.txt.

Steps
1. Read the CSV with pandas and keep only the mapped columns.
2. Drop duplicates (same title+company+location+description, keep the first), blank
   descriptions and descriptions shorter than MIN_DESC_CHARS.
3. Flag tech titles with the frozen regex below.
4. Sample = all tech rows + a random slice of the rest (random_state=SEED) up to TARGET_SIZE.
5. REFERENCE_DATE = latest posted_at in the sample (used later for recency).
6. Batch A = initial load. Batch B = what a later scrape would look like: some jobs are new,
   some are edited, some are missing. The split is stratified by the tech flag, so both
   batches keep a similar tech share.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

SEED = 42
TARGET_SIZE = 20000
MIN_DESC_CHARS = 100

# Batch B recipe, as fractions of the sample (all stratified by the tech flag).
NEW_FRAC = 0.10  # held out of batch A, appear as new jobs in batch B
MISSING_FRAC = 0.05  # in batch A, absent from batch B (to test stale expiry)
EDITED_FRAC = 0.05  # in both, description edited in batch B (to test change detection)
EDIT_SUFFIX = " Update: this role now includes a signing bonus."  # synthetic edit

# Column mapping: our name -> CSV column. Change here if the CSV differs.
COLUMN_MAP = {
    "external_id": "job_id",
    "title": "title",
    "company": "company_name",
    "location": "location",
    "description": "description",
    "posted_at": "listed_time",
    "experience_level": "formatted_experience_level",
    "work_type": "formatted_work_type",
}

# FROZEN tech-title rule (Phase 0 decision, see docs/data_decisions.md). Do not edit without
# re-running the whole sample. Case-insensitive, word boundaries. A title is "tech" if it
# matches TECH_TITLE_RE and does not match TECH_EXCLUDE_RE.
TECH_TITLE_RE = (
    r"(?<!\w)\.net\b|"  # \b cannot sit before a dot, so ".net" needs its own lookbehind
    r"\b(?:software|developer|programmer analyst|devops|sre|site reliability|"
    r"full[ -]?stack|front[ -]?end|back[ -]?end|machine learning|ml engineer|ai engineer|"
    r"data (?:engineer|scientist|analyst|architect)|cloud (?:engineer|architect)|"
    r"qa (?:engineer|automation|analyst)|sdet|python|java|javascript|typescript|react|"
    r"node\.?js|sql|database|cyber ?security|information security|"
    r"(?:software|it|network|cloud) systems? engineer|systems? administrator|"
    r"network engineer|it support|desktop support|help ?desk|web developer|"
    r"mobile developer|android|ios|solutions? architect)\b"
)
TECH_EXCLUDE_RE = r"\b(?:business|content|real estate|product) developer\b"


def is_tech(titles: pd.Series) -> pd.Series:
    hit = titles.str.contains(TECH_TITLE_RE, flags=re.IGNORECASE, regex=True)
    bad = titles.str.contains(TECH_EXCLUDE_RE, flags=re.IGNORECASE, regex=True)
    return hit & ~bad


def share(df: pd.DataFrame) -> str:
    return f"{int(df['is_tech'].sum())} tech of {len(df)} = {100 * df['is_tech'].mean():.1f}%"


def take(df: pd.DataFrame, frac: float) -> pd.Index:
    """Random rows, same fraction inside each tech group (stratified by is_tech)."""
    parts = [g.sample(frac=frac, random_state=SEED) for _, g in df.groupby("is_tech")]
    return pd.concat(parts).index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/postings.csv")
    ap.add_argument("--out-dir", default="data/sample")
    args = ap.parse_args()
    path = Path(args.input)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        lines.append(s)

    raw = pd.read_csv(path, usecols=list(COLUMN_MAP.values()), dtype={"job_id": str})
    df = raw.rename(columns={v: k for k, v in COLUMN_MAP.items()})
    n0 = len(df)

    # ---- cleaning
    dup = df.duplicated(subset=["title", "company", "location", "description"], keep="first")
    desc = df["description"].fillna("").str.strip()
    blank = desc.eq("")
    short = desc.str.len().lt(MIN_DESC_CHARS) & ~blank
    drop = dup | blank | short
    say(f"input rows: {n0}")
    say(f"dropped duplicates: {int(dup.sum())}")
    say(f"dropped blank descriptions (not already duplicates): {int((blank & ~dup).sum())}")
    say(f"dropped short descriptions <{MIN_DESC_CHARS} chars (not already dropped): "
        f"{int((short & ~dup).sum())}")
    df = df[~drop].copy()
    say(f"rows dropped in total: {int(drop.sum())}; rows kept: {len(df)}")

    # ---- fields
    df["title"] = df["title"].fillna("")
    df["posted_at"] = pd.to_datetime(
        pd.to_numeric(df["posted_at"], errors="coerce"), unit="ms", utc=True
    )
    df["is_tech"] = is_tech(df["title"])
    tech = df[df["is_tech"]]
    rest = df[~df["is_tech"]]
    say(f"tech rows in cleaned data: {len(tech)} ({100 * len(tech) / len(df):.1f}%)")
    if len(tech) > TARGET_SIZE:
        sys.exit("More tech rows than TARGET_SIZE; raise TARGET_SIZE.")

    # ---- sample
    n_rest = min(TARGET_SIZE - len(tech), len(rest))
    sample = pd.concat([tech, rest.sample(n=n_rest, random_state=SEED)])
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle
    say(f"sample size: {len(sample)} (all {len(tech)} tech + {n_rest} random non-tech)")
    say(f"sample tech share: {share(sample)}")
    ref = sample["posted_at"].max()
    say(f"REFERENCE_DATE (latest posted_at in sample): {ref.date()} (full: {ref})")
    say(f"posted_at range in sample: {sample['posted_at'].min()} to {ref}")
    say(f"posted_at missing in sample: {int(sample['posted_at'].isna().sum())}")

    # ---- batches
    new_idx = take(sample, NEW_FRAC)
    batch_a = sample.drop(index=new_idx)
    new_rows = sample.loc[new_idx]
    missing_idx = take(batch_a, MISSING_FRAC)
    kept_a = batch_a.drop(index=missing_idx)
    edited_idx = take(kept_a, EDITED_FRAC)
    edited = kept_a.loc[edited_idx].copy()
    edited["description"] = edited["description"].str.rstrip() + EDIT_SUFFIX
    unchanged = kept_a.drop(index=edited_idx)
    batch_b = pd.concat([unchanged, edited, new_rows])
    batch_b = batch_b.sample(frac=1, random_state=SEED)
    manifest = pd.concat([
        pd.DataFrame({"external_id": new_rows["external_id"], "change": "new"}),
        pd.DataFrame({"external_id": edited["external_id"], "change": "edited"}),
        pd.DataFrame({"external_id": batch_a.loc[missing_idx, "external_id"], "change": "missing"}),
    ])
    say("")
    say(f"batch A (initial load): {len(batch_a)} rows, {share(batch_a)}")
    say(f"batch B: {len(batch_b)} rows, {share(batch_b)}")
    say(f"  new jobs (not in A): {len(new_rows)}, {share(new_rows)}")
    say(f"  edited jobs (description changed): {len(edited)}, {share(edited)}")
    say(f"  unchanged jobs: {len(unchanged)}")
    say(f"  missing from B (in A only): {len(missing_idx)}, {share(batch_a.loc[missing_idx])}")

    # ---- write
    cols = ["external_id", "title", "company", "location", "description", "posted_at",
            "experience_level", "work_type", "is_tech"]
    sample[cols].to_csv(out / "sample.csv", index=False)
    batch_a[cols].to_csv(out / "batch_a.csv", index=False)
    batch_b[cols].to_csv(out / "batch_b.csv", index=False)
    manifest.to_csv(out / "batch_b_manifest.csv", index=False)
    say("")
    say(f"files written to {out}: sample.csv, batch_a.csv, batch_b.csv, batch_b_manifest.csv")

    summary = "\n".join(lines)
    (out / "sample_summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"[summary lines: {len(lines)}]")


if __name__ == "__main__":
    main()
