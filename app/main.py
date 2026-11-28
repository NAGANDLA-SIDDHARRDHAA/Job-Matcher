from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import load_settings
from app.db import check_db, create_pool
from app.embeddings import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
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
