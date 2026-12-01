"""eval.runs and eval.build_pool: pool building against a throwaway database with a fake model.
Also checks the pool file has no variant, rank, score or label columns and never changes the jobs table."""
import csv
import json
import random
import sys

import pytest

from app.ingestion import run
from app.search import SearchParams, search
from eval import build_pool
from eval.build_pool import (POOL_COLUMNS, SEED, build_rows, format_summary, main, pool_summary, write_pool)
from eval.runs import VARIANTS, compute_runs, entry_profile, pool_ids, pool_query_text
from test_eval_run import FIX
from test_ingestion import FakeEmbedder, db, mk, pool, write_csv  # noqa: F401  (fixtures)
from test_search import FakeModel, NoClose, settings  # noqa: F401  (fixtures)

JOBS = [
    mk(1, title="Python Backend Engineer", description="Build REST APIs with Python and PostgreSQL.", location="Austin, TX"),
    mk(2, title="Registered Nurse", description="Provide patient care on a surgical unit.", location="Dallas, TX"),
    mk(3, title="Frontend Developer", description="Build interfaces in React and TypeScript.", location="United States"),
    mk(4, title="Data Engineer", description="Python pipelines with Spark and Airflow.", location="Austin, TX"),
    mk(5, title="Senior Backend Engineer", description="Go and Python services on AWS with Docker.", location="Austin, TX"),
    mk(6, title="DevOps Engineer", description="Kubernetes, Terraform and AWS automation.", location="Denver, CO"),
    mk(7, title="Backend Developer", description="Java Spring services with PostgreSQL.", location="Austin, TX"),
    mk(8, title="QA Engineer", description="Test automation with Python and Selenium.", location="Dallas, TX"),
]
ENTRIES = [
    {"id": "p01", "kind": "plain", "query": "python backend engineer"},
    {"id": "q01", "kind": "profile", "target_roles": ["Senior Backend Engineer"], "skills": ["Python", "Postgres", "Basketry"],
     "preferred_locations": ["Austin, TX"]},
]


@pytest.fixture()
def loaded(db, tmp_path):
    run(db, write_csv(tmp_path / "j.csv", JOBS), FakeEmbedder())
    return db


@pytest.fixture()
def runs(loaded, settings):
    return compute_runs(loaded, FakeModel(), settings, ENTRIES)


def details_for(conn_pool, runs):
    ids = sorted({i for r in runs["queries"].values() for i in pool_ids(r)})
    with conn_pool.connection() as c:
        return build_pool.fetch_details(c, ids)


# ---------------------------------------------------------------- runs

def test_runs_shape_and_frozen_config(runs, settings):
    assert list(runs["queries"]) == ["p01", "q01"]
    assert runs["config"]["w_hybrid"] == 0.5 and runs["config"]["rrf_k"] == 60 and runs["config"]["search_depth"] == 50
    assert runs["config"]["reference_date"] == "2024-04-20" and runs["config"]["match_query_variant"] == "A"
    for q in runs["queries"].values():
        assert set(q["variants"]) == set(VARIANTS)
        assert all(len(items) <= 10 for items in q["variants"].values())
        assert all(set(item) == {"id", "score"} for items in q["variants"].values() for item in items)
        assert len(q["fulltext_ids_depth"]) == len(set(q["fulltext_ids_depth"]))
        assert set(q["median_description_chars"]) == {"fulltext", "vector"}
    json.dumps(runs)  # serialisable


def test_query_texts_follow_the_frozen_rules(runs):
    p, q = runs["queries"]["p01"], runs["queries"]["q01"]
    assert p["retrieval_query"] == "python backend engineer" and p["query_text"] == "python backend engineer"
    assert q["retrieval_query"] == "Backend Engineer python postgresql"  # role without Senior + first two mapped skills
    assert q["query_text"] == "Target roles: Senior Backend Engineer | Skills: Python, Postgres, Basketry | (ignore location)"


def test_runs_use_the_production_retrieval(loaded, settings, runs):
    q = runs["queries"]["p01"]
    for mode in ("fulltext", "vector", "hybrid"):
        s = search(loaded, FakeModel(), settings, SearchParams(q="python backend engineer", mode=mode, limit=10))
        assert [i["id"] for i in q["variants"][mode]] == [r["id"] for r in s["results"]], mode
    # hybrid_rerank reorders the SAME 50 hybrid candidates: with 8 jobs, all of them
    assert set(i["id"] for i in q["variants"]["hybrid_rerank"]) == set(i["id"] for i in q["variants"]["hybrid"])


def test_depth_lists_match_the_hybrid_inputs(loaded, settings, runs):
    q = runs["queries"]["p01"]
    ft = search(loaded, FakeModel(), settings, SearchParams(q="python backend engineer", mode="fulltext", limit=50))
    assert q["fulltext_ids_depth"] == [r["id"] for r in ft["results"]]
    assert len(q["vector_ids_depth"]) == 8  # the vector list holds every active job


def test_entry_profile_maps_skills_and_plain_uses_query():
    prof = entry_profile(ENTRIES[1])
    assert prof.skills == ["python", "postgresql"] and prof.preferred_locations == ["Austin, TX"]
    plain = entry_profile(ENTRIES[0])
    assert plain.target_roles == ["python backend engineer"] and plain.skills == ["python"] and plain.preferred_locations == []


def test_pool_query_text():
    assert pool_query_text(ENTRIES[0]) == "python backend engineer"
    assert pool_query_text({"kind": "profile", "target_roles": ["A", "B"], "skills": [], "preferred_locations": ["X, TX"]}) \
        == "Target roles: A, B | Skills: (none) | (ignore location)"


def test_runs_never_write(loaded, settings):
    def state():
        with loaded.connection() as c:
            return c.execute("SELECT count(*), sum(id), count(*) FILTER (WHERE is_active), "
                             "md5(string_agg(external_id || title || coalesce(location, ''), ',' ORDER BY id)) FROM jobs").fetchone()

    before = state()
    compute_runs(loaded, FakeModel(), settings, ENTRIES)
    assert state() == before


def test_runs_transaction_is_read_only(loaded, settings, monkeypatch):
    import eval.runs as er

    def sneaky(conn, model, s, entry):
        conn.execute("UPDATE jobs SET title = 'x'")  # must be refused by the read-only transaction

    monkeypatch.setattr(er, "run_query", sneaky)
    with pytest.raises(Exception, match="read-only"):
        er.compute_runs(loaded, FakeModel(), settings, ENTRIES)


# ---------------------------------------------------------------- pool rows

def test_pool_union_size_and_columns(loaded, runs):
    rows = build_rows(runs, details_for(loaded, runs))
    for qid, q in runs["queries"].items():
        union = {i["id"] for v in VARIANTS for i in q["variants"][v]}
        got = [r["job_id"] for r in rows if r["query_id"] == qid]
        assert len(got) == len(set(got)) == len(union) and set(got) == union
    assert all(list(r) == POOL_COLUMNS for r in rows)
    forbidden = ("variant", "rank", "score", "label", "mode")
    assert not [c for c in POOL_COLUMNS if any(f in c for f in forbidden)]
    assert POOL_COLUMNS == ["query_id", "query_text", "job_id", "external_id", "title", "company", "location",
                            "description_excerpt"]


def test_pool_is_deterministic_and_seed_changes_order(loaded, runs):
    d = details_for(loaded, runs)
    a, b = build_rows(runs, d), build_rows(runs, d)
    assert a == b
    other = build_rows(runs, d, seed=SEED + 1)
    assert {(r["query_id"], r["job_id"]) for r in a} == {(r["query_id"], r["job_id"]) for r in other}
    assert [r["job_id"] for r in a] != [r["job_id"] for r in other]


def test_pool_order_does_not_follow_ids_or_variants(loaded, runs):
    rows = build_rows(runs, details_for(loaded, runs))
    ids = [r["job_id"] for r in rows if r["query_id"] == "p01"]
    assert ids != sorted(ids)  # shuffled
    first = [i["id"] for i in runs["queries"]["p01"]["variants"]["hybrid"]]
    assert ids[:len(first)] != first


def test_excerpt_is_at_most_800_chars(loaded, runs):
    long = "x" * 2000
    with loaded.connection() as c:
        c.execute("UPDATE jobs SET description = %s WHERE external_id = '1'", (long,))
    rows = build_rows(runs, details_for(loaded, runs))
    assert max(len(r["description_excerpt"]) for r in rows) == 800


def test_write_pool_csv_roundtrip(loaded, runs, tmp_path):
    rows = build_rows(runs, details_for(loaded, runs))
    write_pool(rows, tmp_path / "pool.csv")
    with open(tmp_path / "pool.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        back = list(reader)
    assert reader.fieldnames == POOL_COLUMNS and len(back) == len(rows)
    assert back[0]["query_id"] == rows[0]["query_id"] and int(back[0]["job_id"]) == rows[0]["job_id"]


# ---------------------------------------------------------------- summary

def test_pool_summary_by_hand():
    runs = json.loads((FIX / "runs.json").read_text(encoding="utf-8"))
    s = pool_summary(runs)
    # q1: job1 in ft, hybrid, rerank (3); job2 ft (1); job3 all four (4); job4 vec, hybrid, rerank (3); job5 vec (1)
    # q2: 10 in ft, hybrid, rerank (3); 11 in ft, vec (2); 12 in vec, hybrid, rerank (3)
    # q3: 6 in ft, hybrid, rerank (3); 7 in ft, vec, rerank (3); 8 in vec, hybrid (2)
    assert s["per_query"] == {"q1": 5, "q2": 3, "q3": 3} and s["total"] == 11
    assert s["by_variant_count"] == {1: 2, 2: 2, 3: 6, 4: 1}


def test_summary_warns_above_450_but_changes_nothing():
    base = {"per_query": {"q1": 450}, "total": 450, "by_variant_count": {1: 450, 2: 0, 3: 0, 4: 0}}
    assert "WARNING" not in format_summary(base)
    over = dict(base, per_query={"q1": 451}, total=451)
    text = format_summary(over)
    assert "WARNING" in text and "451" in text and "Nothing was changed" in text
    assert "Total pool items: 451" in text and "Items returned by N variants: 1: 450" in text


# ---------------------------------------------------------------- command line

@pytest.fixture()
def cli(monkeypatch, loaded, settings, tmp_path):
    yaml = pytest.importorskip("yaml")
    qfile = tmp_path / "queries.yaml"
    qfile.write_text(yaml.safe_dump({"queries": ENTRIES}), encoding="utf-8")
    import app.config, app.db, app.embeddings

    monkeypatch.setattr(app.config, "load_settings", lambda: settings)
    monkeypatch.setattr(app.db, "create_pool", lambda s: NoClose(loaded))
    monkeypatch.setattr(app.embeddings, "load_model", lambda name: FakeModel())
    out = tmp_path / "out"
    out.mkdir()
    return qfile, out


def test_main_writes_pool_and_runs(cli, capsys):
    qfile, out = cli
    assert main(["--queries", str(qfile), "--out-dir", str(out)]) == 0
    assert (out / "pool.csv").exists() and (out / "runs.json").exists()
    header = (out / "pool.csv").read_text(encoding="utf-8-sig").splitlines()[0]
    assert header == ",".join(POOL_COLUMNS)
    key = json.loads((out / "runs.json").read_text(encoding="utf-8"))
    assert set(key["queries"]) == {"p01", "q01"} and key["seed"] == SEED
    text = capsys.readouterr().out
    assert "Pool size per query:" in text and "p01:" in text and "Total pool items:" in text
    assert "Items returned by N variants:" in text
    assert not (out / "labels.csv").exists()  # the harness never creates labels


def test_main_refuses_to_overwrite_when_labels_exist(cli, capsys):
    qfile, out = cli
    (out / "labels.csv").write_text("query_id,job_id,label\n", encoding="utf-8")
    (out / "pool.csv").write_text("old", encoding="utf-8")
    assert main(["--queries", str(qfile), "--out-dir", str(out)]) == 2
    assert (out / "pool.csv").read_text(encoding="utf-8") == "old" and not (out / "runs.json").exists()
    assert "REFUSED" in capsys.readouterr().err
    assert main(["--queries", str(qfile), "--out-dir", str(out), "--force"]) == 0
    assert (out / "pool.csv").read_text(encoding="utf-8-sig").startswith("query_id,")
    assert (out / "labels.csv").read_text(encoding="utf-8") == "query_id,job_id,label\n"  # labels untouched


def test_main_same_seed_same_pool(cli):
    qfile, out = cli
    main(["--queries", str(qfile), "--out-dir", str(out)])
    first = (out / "pool.csv").read_bytes()
    main(["--queries", str(qfile), "--out-dir", str(out)])
    assert (out / "pool.csv").read_bytes() == first
