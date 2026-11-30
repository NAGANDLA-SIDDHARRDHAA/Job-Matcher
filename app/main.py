import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from app.config import load_settings
from app.db import check_db, create_pool
from app.embeddings import load_model
from app.llm_client import make_client
from app.match import (MatchRequest, MatchResponse, NoUsableProfile, match, profile_from_json,
                       profile_from_text)
from app.profile import Profile, ProfileRequest, build_profile
from app.search import DepthError, SearchParams, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    app.state.settings = settings
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # keep request lines out of the logs
    app.state.llm = make_client(settings)  # None without a key: /profile then uses the fallback
    if app.state.llm is None:
        logging.getLogger("app.llm").warning("LLM_API_KEY is empty: /profile will use the fallback")
    # Fail fast: if the model cannot load or the DB is unreachable, startup raises.
    app.state.model = load_model(settings.embedding_model)
    app.state.pool = create_pool(settings)
    yield
    app.state.pool.close()
    if app.state.llm is not None:
        app.state.llm.close()


app = FastAPI(title="Job Matcher", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    # A plain `def` endpoint runs in FastAPI's threadpool, so the blocking DB call is fine.
    db_ok = check_db(request.app.state.pool)
    model_ok = getattr(request.app.state, "model", None) is not None
    ok = db_ok and model_ok
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ok" if ok else "unavailable",
            "db": db_ok,
            "model_loaded": model_ok,
        },
    )


@app.get(
    "/search",
    summary="Search active jobs (fulltext, vector or hybrid)",
    description=(
        "mode=fulltext uses Postgres full-text search (websearch syntax: terms are ANDed), "
        "mode=vector uses embedding similarity, mode=hybrid fuses both with Reciprocal Rank Fusion. "
        "Only active jobs are searched. **At most 50 results are reachable per query**: "
        "offset + limit must be at most the candidate depth (SEARCH_DEPTH, default 50), "
        "otherwise the response is 422."
    ),
)
def search_endpoint(request: Request, params: Annotated[SearchParams, Query()]):
    # Plain `def`: query embedding and psycopg calls block, so FastAPI runs this in its threadpool.
    state = request.app.state
    try:
        return search(state.pool, state.model, state.settings, params)
    except DepthError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post(
    "/profile",
    response_model=Profile,
    summary="Parse resume text into a profile",
    description=(
        "Parses resume text (1 to 20,000 characters) into target roles, skills, years of experience, "
        "seniority and locations. Uses the Gemini API when LLM_API_KEY is set, otherwise (or when the "
        "LLM fails) a simple rule-based fallback; `parsed_by` says which. years_experience and "
        "seniority are null when there is no basis. Emails, phone numbers and URLs are removed before "
        "anything is sent to the LLM, but names are not: use a synthetic or redacted resume."
    ),
)
def profile_endpoint(request: Request, body: ProfileRequest):
    # Plain `def`: the LLM call is a blocking HTTP request, so FastAPI runs this in its threadpool.
    state = request.app.state
    return build_profile(body.text, state.settings, state.llm)


@app.post(
    "/match",
    response_model=MatchResponse,
    summary="Match jobs to a resume text or a profile",
    description=(
        "Send exactly one of `text` (resume text, parsed like POST /profile) or `profile`. Hybrid search "
        "gets 50 candidates, which are reranked by hybrid score, skills overlap, recency and location. "
        "years_experience and seniority are accepted but not used in scoring. On the text path, skills "
        "found by a plain vocabulary scan of the redacted text are added to the model's skills."
    ),
)
def match_endpoint(request: Request, body: MatchRequest):
    # Plain `def`: the LLM call, the embedding and the psycopg calls block.
    state = request.app.state
    try:
        if body.text is not None:
            profile = profile_from_text(body.text, state.settings, state.llm)
        else:
            profile = profile_from_json(body.profile)
    except NoUsableProfile as e:
        raise HTTPException(status_code=422, detail=str(e))
    return match(state.pool, state.model, state.settings, profile, body.limit)
