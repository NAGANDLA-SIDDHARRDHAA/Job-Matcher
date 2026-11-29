"""Load a CSV of jobs into Postgres: normalise, hash, upsert, embed only new or changed rows,
stamp last_seen_at, and expire jobs that were not seen. Plain SQL, committed in chunks.
"""
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from app.embeddings import embedding_text
from app.normalise import _digest, collapse_ws, normalise_text
from app.skills import extract_skills

SOURCE = "linkedin_kaggle"
# Our field name -> column in the CSV. The batch files from make_sample.py use our names.
# For the raw Kaggle file use: external_id=job_id, company=company_name, posted_at=listed_time.
COLUMN_MAP = {
    "external_id": "external_id",
    "title": "title",
    "company": "company",
    "location": "location",
    "description": "description",
    "posted_at": "posted_at",
}


class DuplicateIdError(Exception):
    pass


@dataclass
class Prepared:
    external_id: str
    title: str
    company: object  # str or None
    location: object  # str or None
    description: str
    posted_at: object  # datetime (UTC) or None
    content_hash: str
    skills: list

    @property
    def embed_text(self) -> str:
        return embedding_text(self.title, self.company, self.description)


@dataclass
class Summary:
    rows_read: int = 0
    skipped: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    reactivated: int = 0
    embedded: int = 0
    expired: int = 0
    active_before_expiry: int = 0
    active_after_expiry: int = 0
    expiry_skipped_reason: str = ""
    seconds: dict = field(default_factory=dict)


def parse_posted_at(value):
    """Epoch milliseconds/seconds or an ISO string -> timezone-aware UTC datetime, else None."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        if value.replace(".", "", 1).isdigit():
            num = float(value)
            return datetime.fromtimestamp(num / 1000 if num > 1e11 else num, tz=timezone.utc)
        dt = datetime.fromisoformat(value)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def prepare_row(raw: dict, skills_fn=extract_skills):
    """Clean one CSV row. Returns None if the row must be skipped (empty id, title or description)."""
    external_id = collapse_ws(raw.get("external_id"))
    title = collapse_ws(raw.get("title"))
    description = normalise_text(raw.get("description"))
    if not external_id or not title or not description:
        return None
    company = collapse_ws(raw.get("company")) or None
    location = collapse_ws(raw.get("location")) or None
    return Prepared(
        external_id=external_id,
        title=title,
        company=company,
        location=location,
        description=description,
        posted_at=parse_posted_at(raw.get("posted_at")),
        content_hash=_digest(title, company or "", location or "", description),
        skills=skills_fn(f"{title} {description}"),
    )


def check_no_duplicate_ids(path, limit=None):
    col = COLUMN_MAP["external_id"]
    ids = pd.read_csv(path, usecols=[col], dtype=str, keep_default_na=False, nrows=limit)[col]
    ids = ids.map(collapse_ws)
    ids = ids[ids != ""]
    dups = ids[ids.duplicated()]
    if len(dups):
        raise DuplicateIdError(
            f"{path}: {dups.nunique()} external_id value(s) appear more than once "
            f"(first: {list(dups.unique()[:5])}). Nothing was written."
        )


UPSERT_SQL = """
INSERT INTO jobs (source, external_id, title, company, location, description, skills,
                  posted_at, content_hash, last_seen_at, is_active, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s)
ON CONFLICT (source, external_id) DO UPDATE SET
    title = EXCLUDED.title, company = EXCLUDED.company, location = EXCLUDED.location,
    description = EXCLUDED.description, skills = EXCLUDED.skills,
    posted_at = EXCLUDED.posted_at, content_hash = EXCLUDED.content_hash,
    last_seen_at = EXCLUDED.last_seen_at, is_active = TRUE, embedding = EXCLUDED.embedding
"""
# Unchanged rows: only skills, last_seen_at and is_active change. posted_at is NOT updated.
TOUCH_SQL = """
UPDATE jobs SET last_seen_at = %s, is_active = TRUE, skills = %s
WHERE source = %s AND external_id = %s
"""


def process_chunk(pool, rows, embed, run_start, source, summary):
    """Classify rows from the database state, embed new and changed rows, write, commit."""
    ids = [r.external_id for r in rows]
    t0 = time.perf_counter()
    with pool.connection() as conn:
        found = conn.execute(
            "SELECT external_id, content_hash, is_active FROM jobs "
            "WHERE source = %s AND external_id = ANY(%s)",
            (source, ids),
        ).fetchall()
    existing = {ext: (h, active) for ext, h, active in found}
    new, changed, unchanged = [], [], []
    for r in rows:
        state = existing.get(r.external_id)
        if state is None:
            new.append(r)
        elif state[0] != r.content_hash:
            changed.append(r)
        else:
            unchanged.append(r)
        if state is not None and not state[1]:
            summary.reactivated += 1
    summary.seconds["db"] = summary.seconds.get("db", 0) + time.perf_counter() - t0

    to_write = new + changed
    vectors = []
    if to_write:
        t0 = time.perf_counter()
        vectors = embed([r.embed_text for r in to_write])
        summary.seconds["embed"] = summary.seconds.get("embed", 0) + time.perf_counter() - t0

    t0 = time.perf_counter()
    with pool.connection() as conn:  # one transaction per chunk, committed on exit
        with conn.cursor() as cur:
            if to_write:
                cur.executemany(
                    UPSERT_SQL,
                    [
                        (source, r.external_id, r.title, r.company, r.location, r.description,
                         r.skills, r.posted_at, r.content_hash, run_start, vec)
                        for r, vec in zip(to_write, vectors)
                    ],
                )
            if unchanged:
                cur.executemany(
                    TOUCH_SQL, [(run_start, r.skills, source, r.external_id) for r in unchanged]
                )
    summary.seconds["db"] += time.perf_counter() - t0
    summary.inserted += len(new)
    summary.updated += len(changed)
    summary.unchanged += len(unchanged)
    summary.embedded += len(to_write)


def count_active(pool, source) -> int:
    with pool.connection() as conn:
        return conn.execute(
            "SELECT count(*) FROM jobs WHERE source = %s AND is_active", (source,)
        ).fetchone()[0]


def expire_stale(pool, source, run_start, stale_days) -> int:
    """Mark jobs not seen since (run_start - stale_days) inactive. stale_days = 0 means
    'not seen in this run'. Compares against run_start, never now()."""
    with pool.connection() as conn:
        cur = conn.execute(
            "UPDATE jobs SET is_active = FALSE WHERE source = %s AND is_active "
            "AND (last_seen_at IS NULL OR last_seen_at < %s::timestamptz - make_interval(days => %s))",
            (source, run_start, stale_days),
        )
        return cur.rowcount


def run(pool, path, embed, stale_days=14, chunk_size=500, limit=None, source=SOURCE,
        skills_fn=extract_skills) -> Summary:
    """Load one CSV file. Returns a Summary. Raises DuplicateIdError before writing anything."""
    summary = Summary()
    t_start = time.perf_counter()
    check_no_duplicate_ids(path, limit)
    with pool.connection() as conn:
        run_start = conn.execute("SELECT now()").fetchone()[0]  # read once, used for every row
    reader = pd.read_csv(
        path, dtype=str, keep_default_na=False, usecols=list(COLUMN_MAP.values()),
        chunksize=chunk_size, nrows=limit,
    )
    prep_seconds = 0.0
    for df in reader:
        t0 = time.perf_counter()
        records = df.rename(columns={v: k for k, v in COLUMN_MAP.items()}).to_dict("records")
        rows = []
        for rec in records:
            p = prepare_row(rec, skills_fn)
            if p is None:
                summary.skipped += 1
            else:
                rows.append(p)
        summary.rows_read += len(records)
        prep_seconds += time.perf_counter() - t0
        if rows:
            process_chunk(pool, rows, embed, run_start, source, summary)
    summary.seconds["prepare"] = prep_seconds

    # The whole file was read (an exception above would have skipped this part).
    summary.active_before_expiry = count_active(pool, source)
    seen = summary.inserted + summary.updated + summary.unchanged
    if limit is not None:
        summary.expiry_skipped_reason = "--limit was used"
    elif seen == 0:
        summary.expiry_skipped_reason = "no valid rows were loaded"
    else:
        summary.expired = expire_stale(pool, source, run_start, stale_days)
    summary.active_after_expiry = count_active(pool, source)
    summary.seconds["total"] = time.perf_counter() - t_start
    return summary
