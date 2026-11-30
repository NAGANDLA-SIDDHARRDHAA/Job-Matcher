"""POST /match: turn a resume text or a profile into a query, retrieve hybrid candidates (the same
code as GET /search), rerank them. Nothing here calls an LLM except build_profile on the text path."""
from datetime import datetime
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.normalise import collapse_ws
from app.profile import Seniority, redact
from app.rerank import rerank
from app.search import hybrid_fuse, _item
from app.skills import canonical_skill, extract_skills

MAX_ROLES = 5
MAX_LOCATIONS = 5
MAX_SKILLS = 30
MAX_QUERY_CHARS = 200
_LEADING_SENIORITY = {"senior", "sr", "junior", "jr", "lead", "staff", "principal"}
Item = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


# ---------------------------------------------------------------- request and response models

class MatchProfileIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_roles: list[Item] = Field(default_factory=list)
    skills: list[Item] = Field(default_factory=list)
    years_experience: Optional[float] = Field(default=None, ge=0, le=50)  # accepted, not used in scoring
    seniority: Optional[Seniority] = None  # accepted, not used in scoring
    preferred_locations: list[Item] = Field(default_factory=list)


class MatchRequest(BaseModel):
    """Exactly one of text or profile. limit 1 to 10."""

    model_config = ConfigDict(extra="forbid")

    text: Optional[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)]] = None
    profile: Optional[MatchProfileIn] = None
    limit: Annotated[int, Field(ge=1, le=10)] = 10

    @field_validator("text")
    @classmethod
    def _no_nul(cls, v):
        return v.replace("\x00", " ") if v is not None else v

    @model_validator(mode="after")
    def _exactly_one(self):
        if (self.text is None) == (self.profile is None):
            raise ValueError("send exactly one of 'text' or 'profile'")
        return self


class MatchProfile(BaseModel):
    """The profile that was used. parsed_by is set only when it came from text."""

    target_roles: list[str]
    skills: list[str]
    years_experience: Optional[float] = None
    seniority: Optional[str] = None
    preferred_locations: list[str]
    parsed_by: Optional[Literal["llm", "fallback"]] = None
    note: Optional[str] = None


class Feature(BaseModel):
    raw: float  # the feature value, 0 to 1
    weight: float
    contribution: float  # weight * raw


class Breakdown(BaseModel):
    hybrid: Feature
    skills: Feature
    recency: Feature
    location: Feature


class MatchResult(BaseModel):
    id: int
    external_id: str
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    posted_at: Optional[datetime] = None
    skills: list[str]
    snippet: str
    final_score: float
    hybrid_rank: int  # rank before reranking (1 = best)
    modes: dict[str, int]
    score_breakdown: Breakdown
    matched_skills: list[str]
    note: Optional[str] = None


class MatchResponse(BaseModel):
    profile: MatchProfile
    query_variant: str
    query: str
    contributing_modes: list[str]
    note: Optional[str] = None
    candidates: int
    limit: int
    count: int
    results: list[MatchResult]


class NoUsableProfile(ValueError):
    """The profile has neither a target role nor a known skill."""


# ---------------------------------------------------------------- query building

def strip_seniority(role: str) -> str:
    """Remove LEADING seniority words (senior, sr, junior, jr, lead, staff, principal), repeatedly.
    'Senior Staff Backend Engineer' -> 'Backend Engineer'. If nothing would be left, keep the role."""
    words = role.split()
    i = 0
    while i < len(words) and words[i].lower().strip(".,-") in _LEADING_SENIORITY:
        i += 1
    return " ".join(words[i:]) or role.strip()


def _parts(profile):
    role = strip_seniority(profile.target_roles[0]) if profile.target_roles else ""
    return role, list(profile.skills[:2])


def query_a(profile) -> str:
    """Role (first target role, leading seniority removed) + the first two skills, ANDed by websearch."""
    role, skills = _parts(profile)
    return collapse_ws(" ".join([role, *skills]))[:MAX_QUERY_CHARS]


def query_a0(profile) -> str:
    """Role only. With no target role, falls back to the first two skills."""
    role, skills = _parts(profile)
    return collapse_ws(role or " ".join(skills))[:MAX_QUERY_CHARS]


def query_c(profile) -> str:
    """'role or skill1 or skill2'. websearch_to_tsquery reads this as (role terms ANDed) OR skill1 OR
    skill2: 'and' binds tighter than 'or'."""
    role, skills = _parts(profile)
    return collapse_ws(" or ".join(p for p in [role, *skills] if p))[:MAX_QUERY_CHARS]


QUERY_BUILDERS = {"A": query_a, "A0": query_a0, "C": query_c}


def profile_query(profile, variant: str = "A") -> str:
    return QUERY_BUILDERS[variant](profile)


def profile_from_query(q: str) -> MatchProfile:
    """For a plain query string: target_roles=[q], skills found in q, no locations. Used by the
    evaluation for hybrid+rerank on plain entries."""
    return MatchProfile(target_roles=[q], skills=extract_skills(q), preferred_locations=[])


# ---------------------------------------------------------------- building the profile used

def _dedupe(items):
    seen, out = set(), []
    for x in items:
        key = x.lower()
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def profile_from_json(p: MatchProfileIn) -> MatchProfile:
    """Skills go through canonical_skill (given order kept, unknown dropped, count in the note).
    Lists are cut to 5 (roles, locations) and 30 (skills); the note says so."""
    notes = []
    skills, dropped = [], 0
    for s in p.skills:
        c = canonical_skill(s)
        if c is None:
            dropped += 1
        elif c not in skills:
            skills.append(c)
    if dropped:
        notes.append(f"{dropped} skill term(s) are not in the skills vocabulary and were dropped.")
    if len(skills) > MAX_SKILLS:
        notes.append(f"skills cut to {MAX_SKILLS}.")
        skills = skills[:MAX_SKILLS]
    roles, locs = _dedupe(p.target_roles), _dedupe(p.preferred_locations)
    if len(roles) > MAX_ROLES:
        notes.append(f"target_roles cut to {MAX_ROLES}.")
    if len(locs) > MAX_LOCATIONS:
        notes.append(f"preferred_locations cut to {MAX_LOCATIONS}.")
    prof = MatchProfile(target_roles=roles[:MAX_ROLES], skills=skills, years_experience=p.years_experience,
                        seniority=p.seniority, preferred_locations=locs[:MAX_LOCATIONS],
                        note=" ".join(notes) or None)
    if not prof.target_roles and not prof.skills:
        raise NoUsableProfile("profile needs at least one target role or one skill from the skills vocabulary")
    return prof


def profile_from_text(text, settings, client) -> MatchProfile:
    """build_profile (never raises), then add skills found by extract_skills on the REDACTED text.
    When the profile came from the fallback its own skills are not used: they were taken from the
    unredacted text, and the redacted scan finds the same skills without those from URLs and emails.
    This union exists only here; POST /profile is unchanged."""
    from app.profile import build_profile

    base = build_profile(text, settings, client)
    scan = extract_skills(redact(text))
    llm_skills = list(base.skills) if base.parsed_by == "llm" else []
    extra = [s for s in scan if s not in llm_skills]
    skills = llm_skills + extra
    notes = [base.note] if base.note else []
    notes.append(f"{len(extra)} skill(s) came from the text scan (extract_skills on the redacted text).")
    if len(skills) > MAX_SKILLS:
        notes.append(f"skills cut to {MAX_SKILLS}.")
        skills = skills[:MAX_SKILLS]
    prof = MatchProfile(target_roles=base.target_roles[:MAX_ROLES], skills=skills,
                        years_experience=base.years_experience, seniority=base.seniority,
                        preferred_locations=base.preferred_locations[:MAX_LOCATIONS],
                        parsed_by=base.parsed_by, note=" ".join(notes))
    if not prof.target_roles and not prof.skills:
        raise NoUsableProfile("could not find a target role or a known skill in the text")
    return prof


# ---------------------------------------------------------------- the match itself

def match(pool, model, settings, profile: MatchProfile, limit: int) -> dict:
    variant = settings.match_query_variant
    q = profile_query(profile, variant)
    with pool.connection() as conn:
        with conn.transaction():
            fused, by_id, used, note = hybrid_fuse(conn, model, settings, q)
    candidates = [_item(by_id[i], ranks, score) for i, score, ranks in fused]
    ranked = rerank(candidates, profile, settings, settings.reference_date)[:limit]
    return {
        "profile": profile,
        "query_variant": variant,
        "query": q,
        "contributing_modes": used,
        "note": note,
        "candidates": len(candidates),
        "limit": limit,
        "count": len(ranked),
        "results": ranked,
    }
