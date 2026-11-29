"""RRF unit tests, request validation, SQL and endpoint tests.
DB tests use the throwaway database from test_ingestion's fixtures and a fake model."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import load_settings
from app.ingestion import run
from app.search import DepthError, Mode, SearchParams, check_depth, make_snippet, rrf, search
from test_ingestion import FakeEmbedder, db, mk, pool, write_csv  # noqa: F401  (fixtures)


# ---------------------------------------------------------------- RRF (pure)

def test_rrf_hand_computed():
    # k = 60. A: rank 1 in both. B: rank 2 in L1 only. C: rank 2 in L2 only. D: rank 3 in L1, 3 in L2.
    out = rrf({"a": ["A", "B", "D"], "b": ["A", "C", "D"]}, k=60)
    got = {i: (s, r) for i, s, r in out}
    assert got["A"][0] == pytest.approx(2 / 61)
    assert got["B"][0] == pytest.approx(1 / 62)
    assert got["D"][0] == pytest.approx(2 / 63)
    assert got["A"][1] == {"a": 1, "b": 1}
    assert [i for i, _, _ in out] == ["A", "D", "B", "C"]  # D (2/63) beats B and C (1/62); B, C tie -> id


def test_rrf_ties_broken_by_id():
    out = rrf({"a": [5], "b": [3]}, k=60)  # both 1/61
    assert [i for i, _, _ in out] == [3, 5]


def test_rrf_item_in_only_one_list():
    out = rrf({"a": [1, 2], "b": []}, k=60)
    assert out[0] == (1, pytest.approx(1 / 61), {"a": 1})
    assert out[1][2] == {"a": 2}


def test_rrf_empty_lists():
    assert rrf({"a": [], "b": []}) == []
    assert rrf({}) == []


def test_rrf_k_parameter():
    small = dict((i, s) for i, s, _ in rrf({"a": [1, 2]}, k=1))
    large = dict((i, s) for i, s, _ in rrf({"a": [1, 2]}, k=1000))
    assert small[1] == pytest.approx(1 / 2) and large[1] == pytest.approx(1 / 1001)
    assert small[1] / small[2] > large[1] / large[2]  # small k favours the top ranks more


def test_rrf_is_deterministic_and_rank_starts_at_one():
    lists = {"a": [9, 8, 7], "b": [7, 9]}
    assert rrf(lists) == rrf(lists)
    assert min(r for _, _, ranks in rrf(lists) for r in ranks.values()) == 1


def test_rrf_repeated_id_counts_once_per_list():
    out = rrf({"a": [1, 1, 2]})
    assert out[0][1] == pytest.approx(1 / 61) and out[0][2] == {"a": 1}


# ---------------------------------------------------------------- helpers

def test_snippet_length_and_word_boundary():
    text = ("word " * 200).strip()
    s = make_snippet(text[:301])
    assert len(s) <= 300 and s.endswith("...") and not s[:-3].endswith("wor")
    assert make_snippet("short") == "short"


def test_check_depth():
    check_depth(10, 40, 50)
    with pytest.raises(DepthError):
        check_depth(10, 41, 50)


@pytest.mark.parametrize("kwargs", [
    {"q": ""}, {"q": "   "}, {"q": "x" * 201}, {"q": "\x00"}, {"q": "a", "limit": 0},
    {"q": "a", "limit": 51}, {"q": "a", "offset": -1}, {"q": "a", "mode": "nope"},
])
def test_params_invalid(kwargs):
    with pytest.raises(Exception):
        SearchParams(**kwargs)


def test_params_trim_and_defaults():
    p = SearchParams(q="  python  ")
    assert p.q == "python" and p.mode == Mode.hybrid and p.limit == 10 and p.offset == 0
    assert SearchParams(q="x" * 200).q == "x" * 200


# ---------------------------------------------------------------- fake model, settings

class FakeModel:
    """Same vectors as FakeEmbedder (deterministic per text)."""

    def __init__(self):
        self.f = FakeEmbedder()

    def encode(self, texts, **kw):
        return self.f(texts)


class NoClose:
    def __init__(self, pool):
        self.pool = pool

    def connection(self):
        return self.pool.connection()

    def close(self):
        pass


@pytest.fixture()
def settings(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    # The sandbox server (pgvector 0.6.2) has no iterative scans; the container (0.8.7) does.
    monkeypatch.setenv("HNSW_ITERATIVE_SCAN", "off")
    return load_settings()


JOBS = [
    mk(1, title="Python Backend Engineer", description="Build REST APIs with Python and PostgreSQL."),
    mk(2, title="Registered Nurse", description="Provide patient care on a surgical unit."),
    mk(3, title="Frontend Developer", description="Build interfaces in React and TypeScript."),
    mk(4, title="Data Engineer", description="Python pipelines with Spark and Airflow."),
]


@pytest.fixture()
def loaded(db, tmp_path):
    run(db, write_csv(tmp_path / "j.csv", JOBS), FakeEmbedder())
    return db


def ids(resp):
    return [r["external_id"] for r in resp["results"]]


def test_fulltext_finds_and_ranks(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="python", mode="fulltext"))
    assert set(ids(r)) == {"1", "4"}
    assert r["requested_mode"] == "fulltext" and r["contributing_modes"] == ["fulltext"]
    assert [x["modes"]["fulltext"] for x in r["results"]] == [1, 2]
    assert all(len(x["snippet"]) <= 300 for x in r["results"])


def test_fulltext_stop_words_only_is_empty_not_error(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="the and of", mode="fulltext"))
    assert r["results"] == [] and r["count"] == 0


def test_fulltext_ands_terms(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="python nurse", mode="fulltext"))
    assert r["results"] == []


def test_vector_returns_all_active_in_order(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="anything", mode="vector", limit=10))
    assert len(r["results"]) == 4
    scores = [x["score"] for x in r["results"]]
    assert scores == sorted(scores, reverse=True)
    assert [x["modes"]["vector"] for x in r["results"]] == [1, 2, 3, 4]


def test_vector_exact_text_is_top(loaded, settings):
    # The fake embedder is deterministic, so embedding a job's own text finds that job first.
    text = "Registered Nurse. Acme. Provide patient care on a surgical unit."
    r = search(loaded, FakeModel(), settings, SearchParams(q=text, mode="vector"))
    assert ids(r)[0] == "2"


def test_active_only(loaded, settings):
    with loaded.connection() as c:
        c.execute("UPDATE jobs SET is_active = FALSE WHERE external_id = '1'")
    for mode in ("fulltext", "vector", "hybrid"):
        r = search(loaded, FakeModel(), settings, SearchParams(q="python", mode=mode))
        assert "1" not in ids(r), mode


def test_pagination_no_overlap_and_ranks_continue(loaded, settings):
    p1 = search(loaded, FakeModel(), settings, SearchParams(q="engineer", mode="vector", limit=2, offset=0))
    p2 = search(loaded, FakeModel(), settings, SearchParams(q="engineer", mode="vector", limit=2, offset=2))
    assert not set(ids(p1)) & set(ids(p2))
    assert [x["modes"]["vector"] for x in p2["results"]] == [3, 4]


def test_hybrid_both_modes_contribute(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="python", mode="hybrid"))
    assert r["requested_mode"] == "hybrid" and r["contributing_modes"] == ["fulltext", "vector"]
    both = [x for x in r["results"] if set(x["modes"]) == {"fulltext", "vector"}]
    assert {x["external_id"] for x in both} == {"1", "4"}
    scores = [x["score"] for x in r["results"]]
    assert scores == sorted(scores, reverse=True)
    assert r["note"] is None


def test_hybrid_falls_back_to_vector_when_fulltext_empty(loaded, settings):
    r = search(loaded, FakeModel(), settings, SearchParams(q="zzzqqq", mode="hybrid"))
    assert r["contributing_modes"] == ["vector"] and "fulltext returned no candidates" in r["note"]
    assert len(r["results"]) == 4 and all(list(x["modes"]) == ["vector"] for x in r["results"])


def test_hybrid_pagination_after_fusion(loaded, settings):
    full = search(loaded, FakeModel(), settings, SearchParams(q="python", mode="hybrid", limit=4))
    p2 = search(loaded, FakeModel(), settings, SearchParams(q="python", mode="hybrid", limit=2, offset=2))
    assert ids(p2) == ids(full)[2:4]


def test_depth_cap_raises(loaded, settings):
    with pytest.raises(DepthError):
        search(loaded, FakeModel(), settings, SearchParams(q="a", mode="vector", limit=10, offset=45))
    search(loaded, FakeModel(), settings, SearchParams(q="a", mode="vector", limit=10, offset=40))


def test_hnsw_settings_issue_set_config_and_do_not_swallow_errors(monkeypatch, settings):
    from app.search import apply_hnsw_settings
    import dataclasses

    seen = []

    class Conn:
        def execute(self, sql, params):
            seen.append((sql, params))

    apply_hnsw_settings(Conn(), dataclasses.replace(settings, hnsw_iterative_scan="strict_order"))
    assert ("SELECT set_config('hnsw.iterative_scan', %s, true)", ("strict_order",)) in seen
    assert ("SELECT set_config('hnsw.ef_search', %s, true)", ("100",)) in seen
    seen.clear()
    apply_hnsw_settings(Conn(), settings)  # "off": iterative_scan is not touched
    assert [p for _, p in seen] == [("100",)]

    class Bad:
        def execute(self, sql, params):
            raise RuntimeError("SET failed")

    with pytest.raises(RuntimeError):
        apply_hnsw_settings(Bad(), settings)


def _iterative_scan_supported(pool):
    import psycopg
    try:
        with pool.connection() as c:
            with c.transaction(force_rollback=True):
                c.execute("SELECT set_config('hnsw.iterative_scan', 'strict_order', true)")
        return True
    except psycopg.Error:
        return False


@pytest.mark.parametrize("value", ["strict_order", "relaxed_order"])
def test_vector_with_iterative_scan_on_pgvector_080_or_later(loaded, settings, value):
    """Needs pgvector >= 0.8.0 (the container image has 0.8.7); skipped on the 0.6.2 sandbox.
    It only checks that the setting is accepted and the query still returns every active row.
    It does NOT measure recall (the table is tiny and the planner may not use the index)."""
    import dataclasses
    if not _iterative_scan_supported(loaded):
        pytest.skip("this Postgres has pgvector < 0.8.0 (no hnsw.iterative_scan)")
    s = dataclasses.replace(settings, hnsw_iterative_scan=value)
    r = search(loaded, FakeModel(), s, SearchParams(q="anything", mode="vector", limit=10))
    assert len(r["results"]) == 4


def test_invalid_iterative_scan_value_fails_loudly(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    monkeypatch.setenv("HNSW_ITERATIVE_SCAN", "sometimes")
    with pytest.raises(RuntimeError):
        load_settings()


# ---------------------------------------------------------------- endpoint

@pytest.fixture()
def client(loaded, settings, monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda name: FakeModel())
    monkeypatch.setattr(main, "create_pool", lambda s: NoClose(loaded))
    with TestClient(main.app) as c:
        yield c


@pytest.mark.parametrize("qs", [
    "", "q=", "q=%20%20", "q=a&limit=0", "q=a&limit=51", "q=a&offset=-1", "q=a&mode=bad",
    "q=a&limit=abc", "q=%00", "q=" + "x" * 201, "q=a&limit=10&offset=45",
])
def test_endpoint_422(client, qs):
    assert client.get("/search?" + qs).status_code == 422


@pytest.mark.parametrize("mode", ["fulltext", "vector", "hybrid"])
def test_endpoint_ok_all_modes(client, mode):
    r = client.get(f"/search?q=python&mode={mode}&limit=5")
    assert r.status_code == 200
    body = r.json()
    assert body["requested_mode"] == mode and body["count"] == len(body["results"])
    for item in body["results"]:
        assert set(item) >= {"id", "external_id", "title", "company", "location", "posted_at",
                             "skills", "snippet", "score", "modes"}
        assert "is_tech" not in item


def test_endpoint_depth_message(client):
    r = client.get("/search?q=python&limit=10&offset=45")
    assert r.status_code == 422 and "at most 50" in r.text


def test_endpoint_weird_input_never_500(client):
    for q in ["C++", "C#", ".NET", "'; DROP TABLE jobs;--", "a & | ! ( )", "\"unclosed", "ñandú 日本語"]:
        for mode in ("fulltext", "vector", "hybrid"):
            assert client.get("/search", params={"q": q, "mode": mode}).status_code == 200, (q, mode)
