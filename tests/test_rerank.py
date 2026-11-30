"""Rerank and profile_query tests. Pure functions: no database, no model, no network.
All expected numbers are computed by hand in the comments."""
import copy
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from app.config import load_settings
from app.match import (MatchProfile, MatchProfileIn, NoUsableProfile, profile_from_json, profile_from_query,
                       profile_query, strip_seniority)
from app.rerank import (hybrid_norm, jaccard, location_score, parse_city_state, recency, rerank)

REF = date(2024, 4, 20)


@pytest.fixture()
def settings(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    for v in ("W_HYBRID", "W_SKILLS", "W_RECENCY", "W_LOCATION", "RECENCY_HALF_LIFE_DAYS", "REFERENCE_DATE",
              "MATCH_QUERY_VARIANT"):
        monkeypatch.delenv(v, raising=False)
    return load_settings()


def prof(skills=(), locs=(), roles=("Engineer",)):
    return SimpleNamespace(skills=list(skills), preferred_locations=list(locs), target_roles=list(roles))


def cand(i, score=1 / 61, skills=(), loc="Austin, TX", posted=datetime(2024, 4, 20, 9, tzinfo=timezone.utc)):
    return {"id": i, "external_id": str(i), "title": f"T{i}", "company": "Acme", "location": loc,
            "posted_at": posted, "skills": None if skills is None else list(skills), "snippet": "s", "score": score, "modes": {"fulltext": i}}


# ---------------------------------------------------------------- settings

def test_default_weights_and_reference_date(settings):
    assert (settings.w_hybrid, settings.w_skills, settings.w_recency, settings.w_location) == (0.5, 0.3, 0.1, 0.1)
    assert settings.recency_half_life_days == 7.0 and settings.reference_date == date(2024, 4, 20)
    assert settings.match_query_variant == "A"


@pytest.mark.parametrize("env", [
    {"W_HYBRID": "-0.1"}, {"W_SKILLS": "nan"}, {"W_SKILLS": "abc"}, {"RECENCY_HALF_LIFE_DAYS": "0"},
    {"RECENCY_HALF_LIFE_DAYS": "-3"}, {"REFERENCE_DATE": "20/04/2024"}, {"MATCH_QUERY_VARIANT": "B"},
    {"W_HYBRID": "0", "W_SKILLS": "0", "W_RECENCY": "0", "W_LOCATION": "0"},
])
def test_invalid_settings_rejected(monkeypatch, env):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises((RuntimeError, ValueError)):
        load_settings()


def test_valid_custom_settings(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    monkeypatch.setenv("W_HYBRID", "0")
    monkeypatch.setenv("W_SKILLS", "2")
    monkeypatch.setenv("REFERENCE_DATE", "2024-05-01")
    monkeypatch.setenv("MATCH_QUERY_VARIANT", "C")
    s = load_settings()
    assert s.w_hybrid == 0 and s.w_skills == 2 and s.reference_date == date(2024, 5, 1) and s.match_query_variant == "C"


# ---------------------------------------------------------------- features

def test_hybrid_norm():
    assert hybrid_norm(2 / 61, 60) == pytest.approx(1.0)  # rank 1 in both lists
    assert hybrid_norm(1 / 61, 60) == pytest.approx(0.5)  # rank 1 in one list only
    assert hybrid_norm(1 / 62, 60) == pytest.approx(61 / 124)  # (1/62) / (2/61)
    assert hybrid_norm(5.0, 60) == 1.0 and hybrid_norm(0, 60) == 0.0


def test_jaccard_hand_computed():
    assert jaccard(["python", "sql"], ["python", "aws", "docker"]) == pytest.approx(1 / 4)  # 1 shared, union 4
    assert jaccard(["a", "b"], ["a", "b"]) == 1.0
    assert jaccard(["a"], ["b"]) == 0.0
    assert jaccard([], ["b"]) == 0.0 and jaccard(["a"], []) == 0.0 and jaccard([], []) == 0.0
    assert jaccard(["a", "a"], ["a"]) == 1.0  # sets


def test_recency_decay():
    ref_day = datetime(2024, 4, 20, 23, 59, tzinfo=timezone.utc)
    assert recency(ref_day, REF, 7) == 1.0  # posted on the reference date
    assert recency(datetime(2024, 4, 13, 1, tzinfo=timezone.utc), REF, 7) == pytest.approx(0.5)  # 7 days
    assert recency(datetime(2024, 4, 6, tzinfo=timezone.utc), REF, 7) == pytest.approx(0.25)  # 14 days
    assert recency(datetime(2024, 4, 19, tzinfo=timezone.utc), REF, 7) == pytest.approx(0.5 ** (1 / 7))
    assert recency(datetime(2024, 4, 25, tzinfo=timezone.utc), REF, 7) == 1.0  # after the reference: age 0
    assert recency(date(2024, 4, 13), REF, 7) == pytest.approx(0.5)  # plain dates work too
    assert recency(datetime(2024, 4, 13, 12), REF, 7) == pytest.approx(0.5)  # naive datetime read as UTC


def test_recency_uses_utc_day():
    # 2024-04-20 23:30 at UTC-5 is 2024-04-21 04:30 UTC: one day after the reference, so age 0.
    from datetime import timedelta
    tz = timezone(timedelta(hours=-5))
    assert recency(datetime(2024, 4, 20, 23, 30, tzinfo=tz), REF, 7) == 1.0


def test_recency_missing_posted_at_is_zero():
    assert recency(None, REF, 7) == 0.0


def test_parse_city_state():
    assert parse_city_state("Austin, TX") == ("austin", "tx")
    assert parse_city_state("  San Francisco ,ca ") == ("san francisco", "ca")
    assert parse_city_state("Nashville Metropolitan Area") is None
    assert parse_city_state("United States") is None
    assert parse_city_state("Austin, Texas, United States") is None
    assert parse_city_state(None) is None and parse_city_state("") is None


@pytest.mark.parametrize("job,prefs,expected", [
    ("Austin, TX", ["Austin, TX"], 1.0),
    ("austin, tx", ["Austin, TX"], 1.0),
    ("Dallas, TX", ["Austin, TX"], 0.5),  # same state
    ("Denver, CO", ["Austin, TX"], 0.0),
    ("United States", ["Austin, TX"], 0.25),  # country-only job, US preference
    ("united states", ["Austin, TX"], 0.25),
    ("United States", ["Remote"], 0.0),
    ("Nashville Metropolitan Area", ["Nashville, TN"], 0.0),  # never matches a City, ST preference
    ("Nashville Metropolitan Area", ["Nashville Metropolitan Area"], 1.0),  # identical text matches
    ("Dallas, TX", ["Denver, CO", "Austin, TX"], 0.5),  # best of the preferences
    ("Austin, TX", ["Denver, CO", "Austin, TX"], 1.0),
    ("Austin, TX", [], 0.0),
    (None, ["Austin, TX"], 0.0),
    ("", ["Austin, TX"], 0.0),
])
def test_location_rules(job, prefs, expected):
    assert location_score(job, prefs) == expected


# ---------------------------------------------------------------- rerank

def test_rerank_hand_computed_final_score(settings):
    # Job: rank 1, found by one list (hybrid 0.5), skills python+aws vs profile python+sql (1/3),
    # posted 7 days before the reference (0.5), same city (1.0).
    # final = 0.5*0.5 + 0.3*(1/3) + 0.1*0.5 + 0.1*1.0 = 0.25 + 0.1 + 0.05 + 0.1 = 0.5
    p = prof(skills=["python", "sql"], locs=["Austin, TX"])
    c = cand(1, score=1 / 61, skills=["python", "aws"], posted=datetime(2024, 4, 13, 8, tzinfo=timezone.utc))
    r = rerank([c], p, settings, REF)[0]
    assert r["final_score"] == pytest.approx(0.5)
    b = r["score_breakdown"]
    assert b["hybrid"] == {"raw": pytest.approx(0.5), "weight": 0.5, "contribution": pytest.approx(0.25)}
    assert b["skills"]["raw"] == pytest.approx(1 / 3) and b["skills"]["contribution"] == pytest.approx(0.1)
    assert b["recency"]["raw"] == pytest.approx(0.5) and b["recency"]["contribution"] == pytest.approx(0.05)
    assert b["location"]["raw"] == 1.0 and b["location"]["contribution"] == pytest.approx(0.1)
    assert r["hybrid_rank"] == 1 and r["matched_skills"] == ["python"] and r["modes"] == {"fulltext": 1}


def test_matched_skills_is_sorted_intersection(settings):
    p = prof(skills=["sql", "python", "go", "zig"])
    r = rerank([cand(1, skills=["python", "aws", "go", "sql"])], p, settings, REF)[0]
    assert r["matched_skills"] == ["go", "python", "sql"]


def test_skills_can_reorder_candidates(settings):
    p = prof(skills=["python"])
    cands = [cand(1, score=1 / 61, skills=["java"]), cand(2, score=1 / 62, skills=["python"])]
    out = rerank(cands, p, settings, REF)
    assert [r["id"] for r in out] == [2, 1]  # 0.5*(0.5*61/62... ) < skills bonus 0.3
    assert out[0]["hybrid_rank"] == 2 and out[1]["hybrid_rank"] == 1


def test_ties_final_then_hybrid_rank_then_id(settings):
    p = prof()
    same = dict(score=1 / 61, skills=[], loc="Nowhere")
    out = rerank([cand(9, **same), cand(3, **same), cand(5, **same)], p, settings, REF)
    assert [r["id"] for r in out] == [9, 3, 5]  # equal finals: hybrid rank (input order) decides
    # equal final and equal hybrid_rank is impossible in one list, but id breaks ties in the sort key:
    assert [r["hybrid_rank"] for r in out] == [1, 2, 3]


def test_missing_profile_signals_are_zero_without_penalty(settings):
    c = cand(1, score=2 / 61, skills=["python"])
    out = rerank([c], prof(), settings, REF)[0]
    b = out["score_breakdown"]
    assert b["skills"]["raw"] == 0.0 and b["location"]["raw"] == 0.0
    assert out["final_score"] == pytest.approx(0.5 * 1.0 + 0.1 * 1.0)  # hybrid + recency only
    assert "no skills" in out["note"] and "no preferred locations" in out["note"]


def test_missing_posted_at_documented_rule(settings):
    out = rerank([cand(1, posted=None)], prof(skills=["a"], locs=["Austin, TX"]), settings, REF)[0]
    assert out["score_breakdown"]["recency"]["raw"] == 0.0 and "posted_at missing" in out["note"]


def test_job_without_skills_or_location(settings):
    out = rerank([cand(1, skills=None, loc=None)], prof(skills=["a"], locs=["Austin, TX"]), settings, REF)[0]
    assert out["skills"] == [] and out["matched_skills"] == [] and out["score_breakdown"]["location"]["raw"] == 0.0


def test_rerank_has_no_side_effects(settings):
    cands = [cand(2, skills=["python"]), cand(1, skills=["go"])]
    p = prof(skills=["go"], locs=["Austin, TX"])
    before_c, before_p = copy.deepcopy(cands), copy.deepcopy(p)
    first = rerank(cands, p, settings, REF)
    assert cands == before_c and p.__dict__ == before_p.__dict__
    assert rerank(cands, p, settings, REF) == first  # deterministic
    first[0]["skills"].append("mutated")
    first[0]["modes"]["x"] = 1
    assert cands == before_c  # outputs do not share lists or dicts with the inputs


def test_empty_candidates(settings):
    assert rerank([], prof(), settings, REF) == []


def test_weights_scale_contributions(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    monkeypatch.setenv("W_HYBRID", "0")
    monkeypatch.setenv("W_RECENCY", "0")
    monkeypatch.setenv("W_LOCATION", "0")
    monkeypatch.setenv("W_SKILLS", "2")
    s = load_settings()
    r = rerank([cand(1, skills=["python"])], prof(skills=["python"]), s, REF)[0]
    assert r["final_score"] == pytest.approx(2.0)


def test_half_life_is_configurable(monkeypatch):
    monkeypatch.setenv("POSTGRES_PASSWORD", "x")
    monkeypatch.setenv("RECENCY_HALF_LIFE_DAYS", "14")
    s = load_settings()
    c = cand(1, posted=datetime(2024, 4, 6, tzinfo=timezone.utc))  # 14 days old
    assert rerank([c], prof(), s, REF)[0]["score_breakdown"]["recency"]["raw"] == pytest.approx(0.5)


# ---------------------------------------------------------------- profile_query

@pytest.mark.parametrize("role,expected", [
    ("Senior Backend Engineer", "Backend Engineer"),
    ("sr. Data Engineer", "Data Engineer"),
    ("Jr Frontend Developer", "Frontend Developer"),
    ("Lead Staff Principal Engineer", "Engineer"),
    ("Staff Software Engineer", "Software Engineer"),
    ("Backend Senior Engineer", "Backend Senior Engineer"),  # only LEADING words
    ("Seniority Manager", "Seniority Manager"),  # whole words only
    ("Senior", "Senior"),  # nothing left: keep the role
    ("  Lead   Nurse ", "Nurse"),
])
def test_strip_seniority(role, expected):
    assert strip_seniority(role) == expected


def test_profile_query_variants():
    p = MatchProfile(target_roles=["Senior Backend Engineer", "Platform Engineer"],
                     skills=["python", "go", "sql"], preferred_locations=[])
    assert profile_query(p, "A") == "Backend Engineer python go"  # first two skills, given order
    assert profile_query(p, "A0") == "Backend Engineer"
    assert profile_query(p, "C") == "Backend Engineer or python or go"


def test_profile_query_without_role_or_skills():
    only_skills = MatchProfile(target_roles=[], skills=["python", "go", "sql"], preferred_locations=[])
    assert profile_query(only_skills, "A") == "python go"
    assert profile_query(only_skills, "A0") == "python go"
    assert profile_query(only_skills, "C") == "python or go"
    only_role = MatchProfile(target_roles=["Nurse"], skills=[], preferred_locations=[])
    assert [profile_query(only_role, v) for v in ("A", "A0", "C")] == ["Nurse"] * 3


def test_profile_from_query():
    p = profile_from_query("python backend engineer")
    assert p.target_roles == ["python backend engineer"] and p.skills == ["python"]
    assert p.preferred_locations == [] and p.parsed_by is None


# ---------------------------------------------------------------- profile_from_json

def test_profile_from_json_maps_skills_in_order_and_counts_drops():
    p = profile_from_json(MatchProfileIn(target_roles=["Engineer"], skills=["Postgres", "Python", "Basketry", "python"]))
    assert p.skills == ["postgresql", "python"]
    assert "1 skill term(s)" in p.note and "Basketry" not in p.note


def test_profile_from_json_caps():
    p = profile_from_json(MatchProfileIn(
        target_roles=[f"Role {i}" for i in range(7)], skills=["python"],
        preferred_locations=[f"City{i}, TX" for i in range(8)]))
    assert len(p.target_roles) == 5 and len(p.preferred_locations) == 5
    assert "target_roles cut to 5" in p.note and "preferred_locations cut to 5" in p.note


def test_profile_from_json_skill_cap_30():
    from app.skills import load_skills
    names = [canonical for canonical, _ in load_skills()][:40]
    assert len(names) == 40
    p = profile_from_json(MatchProfileIn(skills=names))
    assert len(p.skills) == 30 and "skills cut to 30" in p.note


def test_profile_from_json_needs_role_or_known_skill():
    with pytest.raises(NoUsableProfile):
        profile_from_json(MatchProfileIn())
    with pytest.raises(NoUsableProfile):
        profile_from_json(MatchProfileIn(skills=["Basketry"], preferred_locations=["Austin, TX"]))
    assert profile_from_json(MatchProfileIn(target_roles=["Nurse"])).skills == []


def test_profile_from_json_nulls_pass_through_unused():
    p = profile_from_json(MatchProfileIn(target_roles=["Nurse"]))
    assert p.years_experience is None and p.seniority is None and p.parsed_by is None


# ---------------------------------------------------------------- the SQL check matches profile_query

def test_profile_query_counts_sql_uses_the_same_query_texts():
    """sql/checks/profile_query_counts.sql must contain exactly what profile_query() builds for the 10
    profile entries of eval/queries.yaml. Skipped when PyYAML or the files are not in the environment."""
    from pathlib import Path

    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    qfile, sfile = root / "eval" / "queries.yaml", root / "sql" / "checks" / "profile_query_counts.sql"
    if not (qfile.exists() and sfile.exists()):
        pytest.skip("eval/queries.yaml or the SQL check is not in this environment")
    entries = [e for e in yaml.safe_load(qfile.read_text(encoding="utf-8"))["queries"] if e["kind"] == "profile"]
    assert len(entries) == 10
    sql = sfile.read_text(encoding="utf-8")
    for e in entries:
        p = MatchProfile(target_roles=e["target_roles"], skills=e["skills"], preferred_locations=e["preferred_locations"])
        for variant in ("A", "A0", "C"):
            assert "'" + profile_query(p, variant) + "'" in sql, (e["id"], variant)
