"""Rerank hybrid candidates with four features. A PURE function: no database, no model, no clock.

final = w_hybrid * hybrid_norm + w_skills * jaccard + w_recency * recency + w_location * location

The weights and the half-life are UNTUNED GUESSES (see settings and docs). years_experience and
seniority are not used: the jobs table has no experience-level column. A missing profile signal
makes that feature 0 for every job (no penalty, no bonus).
"""
import re
from datetime import date, datetime, timezone

from app.profile import US_STATES

# "City, ST": exactly one comma, a two-letter state. "Nashville Metropolitan Area" does not match.
_CITY_ST = re.compile(r"^\s*([^,]+?)\s*,\s*([A-Za-z]{2})\s*$")
COUNTRY_ONLY = "united states"


def hybrid_norm(rrf_score: float, k: int) -> float:
    """RRF score divided by the largest possible RRF value with two lists, 2 / (k + 1), so it is
    in [0, 1] and comparable across queries. A job found by one list only is at most 0.5."""
    return min(max(rrf_score, 0.0) / (2.0 / (k + 1)), 1.0)


def jaccard(a, b) -> float:
    """|A and B| / |A or B| over skill sets; 0.0 when both are empty."""
    sa, sb = set(a or ()), set(b or ())
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def recency(posted_at, reference_date: date, half_life_days: float) -> float:
    """0.5 ** (age_days / half_life). age_days counts whole calendar days (UTC) between the posting
    date and reference_date. Posted on or after the reference date: 1.0. Missing posted_at: 0.0."""
    if posted_at is None:
        return 0.0
    if isinstance(posted_at, datetime):
        if posted_at.tzinfo is not None:
            posted_at = posted_at.astimezone(timezone.utc)
        posted_day = posted_at.date()
    else:
        posted_day = posted_at
    age = max((reference_date - posted_day).days, 0)
    return 0.5 ** (age / half_life_days)


def parse_city_state(value):
    """'Austin, TX' -> ('austin', 'tx'); anything else -> None."""
    m = _CITY_ST.match(value or "")
    return (m.group(1).lower(), m.group(2).lower()) if m else None


def location_score(job_location, preferred) -> float:
    """Best score over the preferred locations; 0.0 when there are none.
    1.0  same city and state ('Austin, TX' = 'austin, tx'), or identical text otherwise
    0.5  same state, different city
    0.25 the job location is exactly 'United States' and the preference is a US 'City, ST'
    0.0  anything else, including values such as 'Nashville Metropolitan Area' against 'City, ST'."""
    job_text = " ".join((job_location or "").lower().split())
    job_cs = parse_city_state(job_location)
    best = 0.0
    for pref in preferred or ():
        pref_text = " ".join((pref or "").lower().split())
        pref_cs = parse_city_state(pref)
        if not pref_text or not job_text:
            continue
        if pref_text == job_text:
            score = 1.0
        elif pref_cs and job_cs and pref_cs == job_cs:
            score = 1.0
        elif pref_cs and job_cs and pref_cs[1] == job_cs[1]:
            score = 0.5
        elif pref_cs and pref_cs[1].upper() in US_STATES and job_text == COUNTRY_ONLY:
            score = 0.25
        else:
            score = 0.0
        best = max(best, score)
    return best


def rerank(candidates, profile, settings, reference_date: date):
    """candidates: dicts in hybrid order (best first) with id, external_id, title, company, location,
    posted_at, skills, snippet, score (the RRF score) and modes. profile needs .skills and
    .preferred_locations. Returns NEW dicts (inputs are not changed) sorted by final_score
    descending, then hybrid_rank, then id. hybrid_rank is the 1-based position in the input."""
    weights = {"hybrid": settings.w_hybrid, "skills": settings.w_skills,
               "recency": settings.w_recency, "location": settings.w_location}
    profile_skills = sorted(set(profile.skills or ()))
    out = []
    for rank, c in enumerate(candidates, start=1):
        job_skills = list(c.get("skills") or [])
        raw = {
            "hybrid": hybrid_norm(c["score"], settings.rrf_k),
            "skills": jaccard(profile_skills, job_skills),
            "recency": recency(c.get("posted_at"), reference_date, settings.recency_half_life_days),
            "location": location_score(c.get("location"), profile.preferred_locations),
        }
        breakdown = {name: {"raw": raw[name], "weight": weights[name], "contribution": weights[name] * raw[name]}
                     for name in raw}
        notes = []
        if c.get("posted_at") is None:
            notes.append("posted_at missing: recency is 0")
        if not profile_skills:
            notes.append("profile has no skills: skills score is 0")
        if not profile.preferred_locations:
            notes.append("profile has no preferred locations: location score is 0")
        out.append({
            "id": c["id"], "external_id": c["external_id"], "title": c["title"], "company": c["company"],
            "location": c["location"], "posted_at": c.get("posted_at"), "skills": job_skills,
            "snippet": c["snippet"],
            "final_score": sum(v["contribution"] for v in breakdown.values()),
            "hybrid_rank": rank,
            "modes": dict(c["modes"]),
            "score_breakdown": breakdown,
            "matched_skills": sorted(set(profile_skills) & set(job_skills)),
            "note": "; ".join(notes) or None,
        })
    out.sort(key=lambda r: (-r["final_score"], r["hybrid_rank"], r["id"]))
    return out
