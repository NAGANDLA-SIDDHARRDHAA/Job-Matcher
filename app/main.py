from contextlib import asynccontextmanager

from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from app.config import load_settings
from app.db import check_db, create_pool
from app.embeddings import load_model
from app.search import DepthError, SearchParams, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    app.state.settings = settings
    # Fail fast: if the model cannot load or the DB is unreachable, startup raises.
    app.state.model = load_model(settings.embedding_model)
    app.state.pool = create_pool(settings)
    yield
    app.state.pool.close()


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
