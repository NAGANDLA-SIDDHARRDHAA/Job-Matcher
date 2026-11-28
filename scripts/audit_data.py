"""Phase 0: audit the raw LinkedIn postings CSV.

Usage (from the repo root):
    python scripts/audit_data.py [--input data/raw/postings.csv] [--report data/audit_report.txt]

Needs only pandas. Reads the file with pandas (never by splitting lines), writes full
details to the report file and prints a short summary (under 80 lines).
Every number comes from the file; nothing is assumed.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

# Column mapping (kept in one place so it is easy to change).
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
# Extra column only used to cross-check the timestamp unit.
EXTRA_COLS = ["original_listed_time"]

# Words that make a title count as "tech" for the audit. Word-boundary, case-insensitive.
# This is a broad AUDIT heuristic only (it also matches e.g. "Electrical Engineer"). The final sampling rule is decided after the audit.
TECH_TITLE_WORDS = [
    "software", "developer", "engineer", "data", "machine learning", "ml", "ai",
    "backend", "back end", "frontend", "front end", "full stack", "fullstack", "devops",
    "sre", "cloud", "python", "java", "javascript", "typescript", "react", "node",
    "sql", "database", "qa", "sdet", "cyber", "security analyst", "it", "programmer",
    "analytics", "scientist", "architect", "web", "mobile", "android", "ios",
]
TECH_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in TECH_TITLE_WORDS) + r")\b", re.IGNORECASE
)
# Terms that must survive normalisation intact (camelCase). Counted as-is in raw text.
CAMEL_TERMS = ["PostgreSQL", "JavaScript", "TypeScript", "FastAPI", "MongoDB", "GitHub"]


def pct(n, total):
    return f"{100.0 * n / total:.1f}%" if total else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/postings.csv")
    ap.add_argument("--report", default="data/audit_report.txt")
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        sys.exit(f"File not found: {path}. Put postings.csv at data/raw/postings.csv")

    want = list(COLUMN_MAP.values()) + EXTRA_COLS
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing_cols = [c for c in want if c not in header]
    usecols = [c for c in want if c in header]
    # dtype=str for ids so job_id is never turned into a float.
    df = pd.read_csv(path, usecols=usecols, dtype={"job_id": str})
    n = len(df)

    report = []  # full details
    summary = []  # short printout
    PASTE = []  # numbers the user should paste back

    def both(line=""):
        # Everything goes to the report file. The printout only gets the PASTE lines below,
        # which keeps it under 80 lines.
        report.append(line)

    both(f"File: {path}  size_bytes={path.stat().st_size}")
    both(f"pandas={pd.__version__} python={sys.version.split()[0]}")
    both(f"rows={n} columns_in_file={len(header)} missing_mapped_columns={missing_cols}")
    PASTE.append(f"rows={n}, columns_in_file={len(header)}")

    # ---- ids / duplicates
    jid = df["job_id"]
    dup_id = int(jid.duplicated().sum())
    null_id = int(jid.isna().sum())
    both(f"job_id: null={null_id} duplicated={dup_id}")
    key = ["title", "company_name", "location", "description"]
    dup_content = int(df.duplicated(subset=key).sum())
    both(f"rows with identical title+company+location+description to an earlier row: {dup_content}")
    PASTE.append(f"dup_job_id={dup_id}, dup_content_rows={dup_content}")

    # ---- missing values for mapped columns
    both("")
    both("Missing (null or blank) per mapped column:")
    for c in usecols:
        s = df[c]
        blank = s.isna() | (s.astype(str).str.strip() == "")
        both(f"  {c:28s} {int(blank.sum()):>8d}  {pct(blank.sum(), n)}")
        if c in ("title", "description", "location", "company_name", "listed_time"):
            PASTE.append(f"missing {c}={int(blank.sum())}")

    desc = df["description"].fillna("").astype(str)
    title = df["title"].fillna("").astype(str)

    # ---- timestamps
    both("")
    both("Timestamps:")
    for c in ["listed_time", "original_listed_time"]:
        if c not in df:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        nn = s.dropna()
        if nn.empty:
            both(f"  {c}: no numeric values")
            continue
        both(f"  {c}: numeric={len(nn)} min_raw={nn.min():.0f} max_raw={nn.max():.0f}")
        unit = "ms" if nn.median() > 1e11 else "s"
        both(f"  {c}: guessed unit from magnitude = {unit}")
        dt = pd.to_datetime(nn, unit=unit, utc=True, errors="coerce")
        both(f"  {c}: min={dt.min()} max={dt.max()}")
        if c == "listed_time":
            PASTE.append(f"listed_time unit={unit}, min={dt.min()}, max={dt.max()}")
            months = dt.dt.strftime("%Y-%m").value_counts().sort_index()
            report.append("  listed_time rows per month:")
            for m, v in months.items():
                report.append(f"    {m}: {v}")
            top = months.sort_values(ascending=False).head(4)
            both("  busiest months: " + ", ".join(f"{m}={v}" for m, v in top.items()))
            PASTE.append("busiest months: " + ", ".join(f"{m}={v}" for m, v in top.items()))

    # ---- description length
    both("")
    L = desc.str.len()
    both("Description length (chars): " + ", ".join(
        f"{k}={int(v)}" for k, v in L.describe(percentiles=[.01, .05, .5, .95, .99]).items()
        if k not in ("count", "std")))
    for t in (1, 20, 100, 200):
        both(f"  descriptions shorter than {t} chars: {int((L < t).sum())}")
    PASTE.append(f"desc len <20={int((L < 20).sum())}, <100={int((L < 100).sum())}, median={int(L.median())}, p99={int(L.quantile(.99))}")

    # ---- odd characters
    both("")
    both("Odd characters (rows containing them) in description:")
    checks = {
        "U+2028": "\u2028", "U+2029": "\u2029", "NBSP \\xa0": "\xa0",
        "newline \\n": "\n", "carriage return \\r": "\r", "tab": "\t",
    }
    for name, ch in checks.items():
        both(f"  {name:20s} {int(desc.str.contains(ch, regex=False).sum())}")
    ctrl = desc.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", regex=True)
    both(f"  other control chars    {int(ctrl.sum())}")
    nonascii = desc.str.contains(r"[^\x00-\x7f]", regex=True)
    both(f"  any non-ASCII          {int(nonascii.sum())}")
    PASTE.append(
        f"U+2028 rows={int(desc.str.contains(chr(0x2028), regex=False).sum())}, "
        f"U+2029 rows={int(desc.str.contains(chr(0x2029), regex=False).sum())}, "
        f"NBSP rows={int(desc.str.contains(chr(0xa0), regex=False).sum())}"
    )

    # ---- HTML residue and boilerplate
    both("")
    html_tag = desc.str.contains(r"<[A-Za-z/][^>]*>", regex=True)
    entity = desc.str.contains(r"&(?:amp|nbsp|lt|gt|quot|#\d+);", regex=True)
    both(f"HTML tags still in description: {int(html_tag.sum())}; HTML entities: {int(entity.sum())}")
    lead = desc.str.match(r"^\s*job description", case=False)
    both(f"descriptions starting with 'Job description' (any case): {int(lead.sum())}  {pct(lead.sum(), n)}")
    lead_glued = desc.str.match(r"^\s*Job description[A-Z]")
    both(f"  of which glued to a capital letter, e.g. 'Job descriptionA': {int(lead_glued.sum())}")
    glued_dot = desc.str.contains(r"[a-z][.!?][A-Z][a-z]", regex=True)
    glued_colon = desc.str.contains(r"[a-z]:[A-Z][a-z]", regex=True)
    both(f"rows with lowercase+[.!?]+Capital glued (e.g. 'inclusion.Who'): {int(glued_dot.sum())}  {pct(glued_dot.sum(), n)}")
    both(f"rows with lowercase+colon+Capital glued (e.g. 'are:You'): {int(glued_colon.sum())}  {pct(glued_colon.sum(), n)}")
    PASTE.append(
        f"leading 'Job description' rows={int(lead.sum())}, glued_dot rows={int(glued_dot.sum())}, "
        f"glued_colon rows={int(glued_colon.sum())}, html_tag rows={int(html_tag.sum())}"
    )
    # Examples of glued text (first 5), trimmed.
    ex = desc[glued_dot].head(5)
    report.append("Examples of glued text (first 80 chars around the match):")
    for i, t in ex.items():
        m = re.search(r"[a-z][.!?][A-Z][a-z]", t)
        a = max(0, m.start() - 40)
        report.append(f"  job_id={jid[i]}: ...{t[a:m.end() + 40]!r}")

    # ---- camelCase terms
    both("")
    both("camelCase terms found as written in raw descriptions (rows):")
    PASTE.append("camelCase exact rows: " + ", ".join(
        f"{t}={int(desc.str.contains(t, regex=False).sum())}" for t in CAMEL_TERMS))
    for term in CAMEL_TERMS:
        both(f"  {term:12s} exact={int(desc.str.contains(term, regex=False).sum())}"
             f"  any-case={int(desc.str.contains(term, case=False, regex=False).sum())}")

    # ---- location
    both("")
    loc = df["location"].fillna("").astype(str)
    both(f"location: distinct={loc.nunique()}")
    us_only = loc.str.strip().str.lower().isin(["united states", "us", "usa"])
    both(f"  country-only 'United States': {int(us_only.sum())}")
    city_state = loc.str.match(r"^[^,]+, [A-Z]{2}$")
    both(f"  'City, ST' pattern: {int(city_state.sum())}  {pct(city_state.sum(), n)}")
    non_us_style = ~city_state & ~us_only
    both(f"  other formats: {int(non_us_style.sum())}")
    report.append("Top 25 locations:")
    for k, v in loc.value_counts().head(25).items():
        report.append(f"  {k!r}: {v}")
    both("  top 8: " + "; ".join(f"{k}={v}" for k, v in loc.value_counts().head(8).items()))
    report.append("Sample of 'other format' locations:")
    for k in loc[non_us_style].drop_duplicates().head(25):
        report.append(f"  {k!r}")
    PASTE.append(f"location: distinct={loc.nunique()}, country-only US={int(us_only.sum())}, City-ST={int(city_state.sum())}, other={int(non_us_style.sum())}")

    # ---- categorical columns
    for c in ("formatted_experience_level", "formatted_work_type"):
        if c in df:
            both("")
            vc = df[c].fillna("<missing>").value_counts()
            both(f"{c}: " + "; ".join(f"{k}={v}" for k, v in vc.items()))
            PASTE.append(f"{c}: " + "; ".join(f"{k}={v}" for k, v in vc.items()))

    # ---- tech titles
    both("")
    tech = title.str.contains(TECH_RE, regex=True)
    both(f"Titles matching tech heuristic ({len(TECH_TITLE_WORDS)} words): {int(tech.sum())}  {pct(tech.sum(), n)}")
    PASTE.append(f"tech-title rows (heuristic)={int(tech.sum())}")
    both("  most common tech-matching titles: " + "; ".join(
        f"{k}={v}" for k, v in title[tech].value_counts().head(8).items()))
    report.append("Top 40 tech-matching titles:")
    for k, v in title[tech].value_counts().head(40).items():
        report.append(f"  {k!r}: {v}")
    report.append("Top 40 NON-matching titles:")
    for k, v in title[~tech].value_counts().head(40).items():
        report.append(f"  {k!r}: {v}")
    report.append("Random 40 tech-matching titles (random_state=42), to eyeball false positives:")
    for k in title[tech].sample(min(40, int(tech.sum())), random_state=42):
        report.append(f"  {k!r}")
    both(f"  distinct titles: {title.nunique()}; distinct companies: {df['company_name'].nunique()}")

    # ---- write
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n", encoding="utf-8")

    summary.append(f"Audit of {path} ({n} rows). Full details written to {out}")
    summary.append("=== PASTE BACK THESE LINES ===")
    summary.extend(PASTE)
    summary.append("=== END ===")
    print("\n".join(summary))
    print(f"[summary lines: {len(summary)}]")


if __name__ == "__main__":
    main()
