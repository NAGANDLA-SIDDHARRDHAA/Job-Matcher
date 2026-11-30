"""POST /match: shared retrieval, reranking against a throwaway database, endpoint validation.
No network: FakeModel for embeddings, a fake HTTP transport for the LLM."""
import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.match import MatchProfile, match
from app.search import SearchParams, search
from test_profile import GOOD, Harness, gem
from test_search import FakeModel, NoClose, ids, loaded, settings  # noqa: F401  (fixtures)
from test_ingestion import db, pool  # noqa: F401  (fixtures)


def profile(**kw):
    base = dict(target_roles=["Backend Engineer"], skills=["python", "postgresql"], preferred_locations=["Austin, TX"])
    base.update(kw)
    return MatchProfile(**base)


# ---------------------------------------------------------------- match() against the database

def test_match_uses_the_same_hybrid_candidates_as_search(loaded, settings):
    p = profile()
    out = match(loaded, FakeModel(), settings, p, 10)
    q = out["query"]
    assert q == "Backend Engineer python postgresql" and out["query_variant"] == "A"
    s = search(loaded, FakeModel(), settings, SearchParams(q=q, mode="hybrid", limit=50))
    by_rank = sorted(out["results"], key=lambda r: r["hybrid_rank"])
    assert [r["external_id"] for r in by_rank] == ids(s)  # same ids, same order before reranking
    assert out["candidates"] == len(s["results"]) == 4
    assert {r["external_id"]: r["modes"] for r in out["results"]} == {x["external_id"]: x["modes"] for x in s["results"]}


def test_match_ranks_matching_job_first_and_computes_matched_skills(loaded, settings):
    out = match(loaded, FakeModel(), settings, profile(), 10)
    top = out["results"][0]
    assert top["external_id"] == "1" and top["matched_skills"] == ["postgresql", "python"]
    union = set(top["skills"]) | {"python", "postgresql"}
    assert top["score_breakdown"]["skills"]["raw"] == pytest.approx(2 / len(union))  # hand rule: shared / union
    assert top["score_breakdown"]["location"]["raw"] == 0.0  # "Austin" is not "City, ST"
    assert all(len(r["snippet"]) <= 300 for r in out["results"])
    scores = [r["final_score"] for r in out["results"]]
    assert scores == sorted(scores, reverse=True)


def test_match_limit_and_variants(loaded, settings):
    assert match(loaded, FakeModel(), settings, profile(), 2)["count"] == 2
    a0 = match(loaded, FakeModel(), dataclasses.replace(settings, match_query_variant="A0"), profile(), 10)
    assert a0["query"] == "Backend Engineer" and a0["query_variant"] == "A0"
    c = match(loaded, FakeModel(), dataclasses.replace(settings, match_query_variant="C"), profile(), 10)
    assert c["query"] == "Backend Engineer or python or postgresql"
    assert {"1", "4"} <= {r["external_id"] for r in c["results"] if "fulltext" in r["modes"]}  # OR widens fulltext


def test_match_reference_date_not_today(loaded, settings):
    out = match(loaded, FakeModel(), settings, profile(), 10)
    # fixture jobs are posted 2024-04-18 10:00 UTC; reference date 2024-04-20 -> 2 days old
    assert out["results"][0]["score_breakdown"]["recency"]["raw"] == pytest.approx(0.5 ** (2 / 7))


def test_match_inactive_jobs_excluded(loaded, settings):
    with loaded.connection() as c:
        c.execute("UPDATE jobs SET is_active = FALSE WHERE external_id = '1'")
    out = match(loaded, FakeModel(), settings, profile(), 10)
    assert "1" not in [r["external_id"] for r in out["results"]]


def test_match_when_fulltext_is_empty_falls_back_to_vector(loaded, settings):
    out = match(loaded, FakeModel(), settings, profile(target_roles=["Zzzqqq"], skills=[]), 10)
    assert out["contributing_modes"] == ["vector"] and "fulltext returned no candidates" in out["note"]
    assert out["count"] == 4


# ---------------------------------------------------------------- endpoint

@pytest.fixture()
def api(monkeypatch, settings, loaded):
    def make(replies=None, key=True):
        h = Harness(settings, replies or [])
        monkeypatch.setattr(main, "load_model", lambda name: FakeModel())
        monkeypatch.setattr(main, "create_pool", lambda s: NoClose(loaded))
        monkeypatch.setattr(main, "make_client", lambda s: h.client if key else None)
        return TestClient(main.app), h

    return make


KEYS = {"profile", "query_variant", "query", "contributing_modes", "note", "candidates", "limit", "count", "results"}
RESULT_KEYS = {"id", "external_id", "title", "company", "location", "posted_at", "skills", "snippet", "final_score",
               "hybrid_rank", "modes", "score_breakdown", "matched_skills", "note"}


def test_endpoint_profile_path(api):
    c, h = api()
    with c:
        r = c.post("/match", json={"profile": {"target_roles": ["Senior Backend Engineer"],
                                              "skills": ["Python", "Postgres", "Basketry"],
                                              "years_experience": None, "seniority": None,
                                              "preferred_locations": ["Austin, TX"]}, "limit": 3})
    body = r.json()
    assert r.status_code == 200 and set(body) == KEYS and h.requests == []  # no LLM call on this path
    assert body["count"] == 3 and body["limit"] == 3 and body["query"] == "Backend Engineer python postgresql"
    assert set(body["results"][0]) == RESULT_KEYS
    assert set(body["results"][0]["score_breakdown"]) == {"hybrid", "skills", "recency", "location"}
    assert set(body["results"][0]["score_breakdown"]["hybrid"]) == {"raw", "weight", "contribution"}
    assert body["profile"]["parsed_by"] is None and body["profile"]["skills"] == ["python", "postgresql"]
    assert "1 skill term(s)" in body["profile"]["note"]
    assert body["results"][0]["external_id"] == "1"


def test_endpoint_default_limit_is_10(api):
    c, _ = api()
    with c:
        r = c.post("/match", json={"profile": {"skills": ["python"]}})
    assert r.status_code == 200 and r.json()["limit"] == 10 and r.json()["count"] == 4


def test_endpoint_text_path_llm_and_scan_union(api):
    # The model returns only python; the text also mentions react, which only the scan finds.
    c, h = api([gem({"target_roles": ["Backend Engineer"], "skills": ["Python"], "preferred_locations": []})])
    with c:
        r = c.post("/match", json={"text": "Backend Engineer. Python and React. Reach me at a@b.com"})
    p = r.json()["profile"]
    assert r.status_code == 200 and p["parsed_by"] == "llm"
    assert p["skills"] == ["python", "react"]
    assert "1 skill(s) came from the text scan" in p["note"]
    assert "a@b.com" not in str(h.requests)  # the scan is local; the LLM only ever saw redacted text


def test_endpoint_text_path_fallback_has_no_skills_from_urls(api):
    c, _ = api([500, 500, 500])
    with c:
        r = c.post("/match", json={"text": "Backend Engineer\nSee https://github.com/someone for code. Python."})
    p = r.json()["profile"]
    assert r.status_code == 200 and p["parsed_by"] == "fallback"
    assert "github" not in p["skills"] and "python" in p["skills"]


def test_endpoint_text_path_no_key_works(api):
    c, _ = api(key=False)
    with c:
        r = c.post("/match", json={"text": "Python developer with PostgreSQL. Austin, TX"})
    assert r.status_code == 200 and r.json()["profile"]["parsed_by"] == "fallback"
    assert r.json()["profile"]["preferred_locations"] == ["Austin, TX"]


def test_endpoint_never_500_when_llm_client_crashes(api, monkeypatch):
    c, h = api()

    class Boom:
        def generate(self, *a, **k):
            raise RuntimeError("kaboom")

        def close(self):
            pass

    monkeypatch.setattr(main, "make_client", lambda s: Boom())
    with c:
        r = c.post("/match", json={"text": "Python developer"})
    assert r.status_code == 200 and r.json()["profile"]["parsed_by"] == "fallback"


@pytest.mark.parametrize("replies", [[500, 500, 500], [401], [httpx.ConnectError("x")] * 3, [gem("bad"), gem("bad")]])
def test_endpoint_never_500_when_llm_fails(api, replies):
    c, _ = api(replies)
    with c:
        r = c.post("/match", json={"text": "Senior Python Developer, 6 years of experience, Austin, TX"})
    assert r.status_code == 200 and r.json()["profile"]["parsed_by"] == "fallback"


def test_endpoint_text_with_nothing_usable_is_422(api):
    c, _ = api(key=False)
    with c:
        r = c.post("/match", json={"text": "zzz qqq"})
    assert r.status_code == 422 and "could not find" in r.json()["detail"]


@pytest.mark.parametrize("payload", [
    {},  # neither
    {"text": "python", "profile": {"skills": ["python"]}},  # both
    {"profile": {}},  # empty profile
    {"profile": {"skills": []}},
    {"profile": {"skills": ["Basketry"]}},  # only unknown skills
    {"profile": {"target_roles": ["  "]}},
    {"profile": {"skills": ["python"]}, "limit": 0},
    {"profile": {"skills": ["python"]}, "limit": 11},
    {"profile": {"skills": ["python"]}, "limit": "x"},
    {"text": "x" * 20001},
    {"text": "   "},
    {"text": ""},
    {"text": 5},
    {"profile": {"skills": ["python"], "years_experience": 99}},
    {"profile": {"skills": ["python"], "seniority": "wizard"}},
    {"profile": {"skills": ["python"], "extra": 1}},
    {"profile": {"skills": ["x" * 101]}},
    {"profile": {"skills": "python"}},
    {"profile": "python"},
    {"profile": None},
    {"text": None},
    {"text": "python", "unknown": 1},
])
def test_endpoint_422(api, payload):
    c, h = api([gem(GOOD)])
    with c:
        r = c.post("/match", json=payload)
    assert r.status_code == 422 and h.requests == []


def test_endpoint_422_not_json(api):
    c, _ = api()
    with c:
        assert c.post("/match", content=b"nope", headers={"content-type": "application/json"}).status_code == 422


def test_endpoint_accepts_exactly_20000_chars(api):
    c, _ = api(key=False)
    with c:
        r = c.post("/match", json={"text": "Python developer. " + "a" * 19982})
    assert r.status_code == 200


def test_endpoint_caps(api):
    c, _ = api()
    with c:
        r = c.post("/match", json={"profile": {"target_roles": [f"Role {i}" for i in range(7)],
                                              "skills": ["python"],
                                              "preferred_locations": [f"City{i}, TX" for i in range(6)]}})
    p = r.json()["profile"]
    assert r.status_code == 200 and len(p["target_roles"]) == 5 and len(p["preferred_locations"]) == 5
