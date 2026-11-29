"""Ingestion tests. DB tests use a throwaway database (jobmatcher_test_<random>) that is created
and dropped by a fixture; they never touch the demo database. The embedder is a fake."""
import csv
import os
import uuid
from pathlib import Path

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from app import ingestion
from app.db import _configure
from app.ingestion import DuplicateIdError, parse_posted_at, run

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic_jobs.csv"
SCHEMA = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
FIELDS = ["external_id", "title", "company", "location", "description", "posted_at"]


class FakeEmbedder:
    def __init__(self):
        self.calls = 0
        self.texts = 0

    def __call__(self, texts):
        self.calls += 1
        self.texts += len(texts)
        out = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            v = rng.normal(size=384).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.array(out)


class BoomEmbedder(FakeEmbedder):
    def __init__(self, fail_on_call):
        super().__init__()
        self.fail_on_call = fail_on_call

    def __call__(self, texts):
        if self.calls + 1 == self.fail_on_call:
            raise RuntimeError("boom")
        return super().__call__(texts)


def _conninfo(dbname):
    return make_conninfo(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        user=os.environ.get("POSTGRES_USER", "jobmatcher"),
        password=os.environ.get("POSTGRES_PASSWORD", "x"),
        dbname=dbname,
    )


@pytest.fixture(scope="module")
def pool():
    test_db = f"jobmatcher_test_{uuid.uuid4().hex[:10]}"
    assert test_db != os.environ.get("POSTGRES_DB", "jobmatcher")
    try:
        admin = psycopg.connect(_conninfo("postgres"), autocommit=True)
    except psycopg.OperationalError as e:
        pytest.skip(f"no Postgres server reachable for DB tests: {e}")
    admin.execute(f'CREATE DATABASE "{test_db}"')
    try:
        with psycopg.connect(_conninfo(test_db), autocommit=True) as c:
            c.execute(SCHEMA.read_text())
        p = ConnectionPool(_conninfo(test_db), min_size=1, max_size=3, configure=_configure, open=True)
        yield p
        p.close()
    finally:
        admin.execute(f'DROP DATABASE IF EXISTS "{test_db}" WITH (FORCE)')
        admin.close()


@pytest.fixture()
def db(pool):
    with pool.connection() as c:
        c.execute("TRUNCATE jobs RESTART IDENTITY")
    return pool


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return path


def mk(i, **kw):
    r = {"external_id": str(i), "title": f"Job {i}", "company": "Acme", "location": "Austin",
         "description": f"Build things number {i} with Python.", "posted_at": "2024-04-18 10:00:00+00:00"}
    r.update(kw)
    return r


def scalar(pool, sql, *args):
    with pool.connection() as c:
        return c.execute(sql, args).fetchone()[0]


# ---------- unit tests (no database) ----------

def test_parse_posted_at():
    assert parse_posted_at("2024-04-18 10:00:00+00:00").isoformat() == "2024-04-18T10:00:00+00:00"
    assert parse_posted_at("2024-04-18 10:00:00").tzinfo is not None  # naive -> UTC
    assert parse_posted_at("1713571200000").isoformat() == "2024-04-20T00:00:00+00:00"
    assert parse_posted_at("1713571200").isoformat() == "2024-04-20T00:00:00+00:00"
    assert parse_posted_at("") is None and parse_posted_at("garbage") is None


def test_duplicate_ids_stop_before_any_write(tmp_path):
    path = write_csv(tmp_path / "d.csv", [mk(1), mk(2), mk(1)])
    with pytest.raises(DuplicateIdError):
        ingestion.check_no_duplicate_ids(path)


# ---------- database tests ----------

def test_fixture_loads_and_second_run_embeds_zero(db):
    e1 = FakeEmbedder()
    s1 = run(db, FIXTURE, e1, stale_days=14, chunk_size=10)
    assert s1.inserted == 42 - s1.skipped and s1.embedded == s1.inserted
    assert scalar(db, "SELECT count(*) FROM jobs") == s1.inserted
    e2 = FakeEmbedder()
    s2 = run(db, FIXTURE, e2, stale_days=14, chunk_size=10)
    assert s2.embedded == 0 and e2.calls == 0
    assert s2.unchanged == s1.inserted and s2.inserted == 0 and s2.updated == 0


def test_stored_description_is_normalised_and_empty_becomes_null(db):
    run(db, FIXTURE, FakeEmbedder())
    assert scalar(db, "SELECT count(*) FROM jobs WHERE description ~ '<[a-z/]' OR description LIKE '%%&amp;%%'") == 0
    assert scalar(db, "SELECT count(*) FROM jobs WHERE company = '' OR location = ''") == 0
    assert scalar(db, "SELECT count(*) FROM jobs WHERE company IS NULL") >= 1
    assert scalar(db, "SELECT count(*) FROM jobs WHERE location IS NULL") >= 1


def test_edit_counts_as_updated_and_company_change_too(db, tmp_path):
    p = write_csv(tmp_path / "a.csv", [mk(1), mk(2), mk(3)])
    run(db, p, FakeEmbedder())
    p2 = write_csv(tmp_path / "b.csv", [mk(1, description="Different text entirely."),
                                        mk(2, company="Other Co"), mk(3)])
    e = FakeEmbedder()
    s = run(db, p2, e)
    assert (s.updated, s.unchanged, s.inserted, s.embedded) == (2, 1, 0, 2)
    assert scalar(db, "SELECT company FROM jobs WHERE external_id='2'") == "Other Co"
    assert scalar(db, "SELECT description FROM jobs WHERE external_id='1'") == "Different text entirely."


def test_whitespace_only_change_is_unchanged(db, tmp_path):
    run(db, write_csv(tmp_path / "a.csv", [mk(1)]), FakeEmbedder())
    s = run(db, write_csv(tmp_path / "b.csv", [mk(1, title=" JOB   1", description="build THINGS number 1  with python.")]), FakeEmbedder())
    assert s.unchanged == 1 and s.updated == 0


def test_expiry_and_reactivation(db, tmp_path):
    run(db, write_csv(tmp_path / "a.csv", [mk(1), mk(2), mk(3)]), FakeEmbedder())
    s = run(db, write_csv(tmp_path / "b.csv", [mk(1), mk(2)]), FakeEmbedder(), stale_days=0)
    assert s.expired == 1 and s.active_before_expiry == 3 and s.active_after_expiry == 2
    assert scalar(db, "SELECT is_active FROM jobs WHERE external_id='3'") is False
    s = run(db, write_csv(tmp_path / "c.csv", [mk(1), mk(2), mk(3)]), FakeEmbedder(), stale_days=0)
    assert s.reactivated == 1 and s.unchanged == 3 and s.expired == 0
    assert scalar(db, "SELECT is_active FROM jobs WHERE external_id='3'") is True


def test_stale_window_keeps_recent_jobs(db, tmp_path):
    run(db, write_csv(tmp_path / "a.csv", [mk(1), mk(2)]), FakeEmbedder())
    s = run(db, write_csv(tmp_path / "b.csv", [mk(1)]), FakeEmbedder(), stale_days=14)
    assert s.expired == 0 and scalar(db, "SELECT count(*) FROM jobs WHERE is_active") == 2


def test_limit_skips_expiry(db, tmp_path):
    run(db, write_csv(tmp_path / "a.csv", [mk(1), mk(2), mk(3)]), FakeEmbedder())
    s = run(db, tmp_path / "a.csv", FakeEmbedder(), stale_days=0, limit=1)
    assert s.expired == 0 and "limit" in s.expiry_skipped_reason
    assert scalar(db, "SELECT count(*) FROM jobs WHERE is_active") == 3


def test_duplicate_id_in_file_raises_before_any_write(db, tmp_path):
    p = write_csv(tmp_path / "d.csv", [mk(1), mk(2), mk(1)])
    with pytest.raises(DuplicateIdError):
        run(db, p, FakeEmbedder(), chunk_size=1)
    assert scalar(db, "SELECT count(*) FROM jobs") == 0


def test_skills_recomputed_on_unchanged_rows_and_posted_at_not_updated(db, tmp_path):
    p = write_csv(tmp_path / "a.csv", [mk(1)])
    run(db, p, FakeEmbedder(), skills_fn=lambda t: ["old"])
    before = scalar(db, "SELECT posted_at FROM jobs WHERE external_id='1'")
    p2 = write_csv(tmp_path / "b.csv", [mk(1, posted_at="2024-04-19 10:00:00+00:00")])
    s = run(db, p2, FakeEmbedder(), skills_fn=lambda t: ["new"])
    assert s.unchanged == 1
    assert scalar(db, "SELECT skills FROM jobs WHERE external_id='1'") == ["new"]
    assert scalar(db, "SELECT posted_at FROM jobs WHERE external_id='1'") == before  # documented


def test_skipped_rows_counted(db, tmp_path):
    p = write_csv(tmp_path / "a.csv", [mk(1), mk(2, title=""), mk(3, description=" "), mk(4)])
    s = run(db, p, FakeEmbedder())
    assert (s.rows_read, s.skipped, s.inserted) == (4, 2, 2)


def test_single_last_seen_at_equals_run_start(db):
    run(db, FIXTURE, FakeEmbedder(), chunk_size=7)
    assert scalar(db, "SELECT count(DISTINCT last_seen_at) FROM jobs") == 1
    run(db, FIXTURE, FakeEmbedder(), chunk_size=7)
    assert scalar(db, "SELECT count(DISTINCT last_seen_at) FROM jobs") == 1


def test_interrupted_run_resumes(db, tmp_path):
    p = write_csv(tmp_path / "a.csv", [mk(i) for i in range(1, 11)])
    with pytest.raises(RuntimeError):
        run(db, p, BoomEmbedder(fail_on_call=3), chunk_size=3)
    assert scalar(db, "SELECT count(*) FROM jobs") == 6  # two chunks were committed
    e = FakeEmbedder()
    s = run(db, p, e, chunk_size=3)
    assert s.unchanged == 6 and s.inserted == 4 and e.texts == 4
    assert scalar(db, "SELECT count(*) FROM jobs") == 10


def test_skills_stored_from_real_extractor(db):
    run(db, FIXTURE, FakeEmbedder())
    assert scalar(db, "SELECT count(*) FROM jobs WHERE 'python' = ANY(skills)") > 0
    assert scalar(db, "SELECT count(*) FROM jobs WHERE 'java' = ANY(skills) AND description NOT ILIKE '%%java%%'") == 0
