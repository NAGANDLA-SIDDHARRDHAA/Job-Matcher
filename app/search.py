"""GET /search: full-text, vector and hybrid (Reciprocal Rank Fusion) search over active jobs.

Plain SQL with psycopg. rrf() is a pure function with no database or model in it.
"""
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.normalise import collapse_ws

SNIPPET_CHARS = 300
COLUMNS = "id, external_id, title, company, location, posted_at, skills, left(description, 301) AS head"


class Mode(str, Enum):
    vector = "vector"
    fulltext = "fulltext"
    hybrid = "hybrid"


class SearchParams(BaseModel):
    """Query parameters. Anything invalid becomes a 422 from FastAPI, never a 500."""

    q: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    mode: Mode = Mode.hybrid
    limit: Annotated[int, Field(ge=1, le=50)] = 10
    offset: Annotated[int, Field(ge=0)] = 0

    @field_validator("q")
    @classmethod
    def _q_clean(cls, v):
        # Control characters (for example NUL, which Postgres text cannot hold) become spaces.
        v = collapse_ws(v)
        if not v:
            raise ValueError("q must contain visible characters")
        return v


class DepthError(ValueError):
    pass


def check_depth(limit: int, offset: int, depth: int) -> None:
    if offset + limit > depth:
        raise DepthError(
            f"offset + limit must be at most {depth} (at most {depth} results are reachable per "
            f"query); got offset={offset}, limit={limit}"
        )


def make_snippet(head: str, n: int = SNIPPET_CHARS) -> str:
    """head is the first n+1 characters of the description. Result is at most n characters."""
    if len(head) <= n:
        return head
    cut = head[: n - 3]
    space = cut.rfind(" ")
    if space > n // 2:
        cut = cut[:space]
    return cut.rstrip() + "..."


def rrf(ranked: dict, k: int = 60) -> list:
    """Reciprocal Rank Fusion. ranked: {mode_name: [id, id, ...]} best first, rank starts at 1.
    Returns [(id, score, {mode_name: rank})] sorted by score descending, then id ascending.
    score = sum over the lists that contain the id of 1 / (k + rank)."""
    scores, ranks = {}, {}
    for mode_name, ids in ranked.items():
        for rank, item in enumerate(ids, start=1):
            if mode_name in ranks.get(item, {}):
                continue  # an id repeated inside one list counts once, at its best rank
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(item, {})[mode_name] = rank
    return sorted(((i, s, ranks[i]) for i, s in scores.items()), key=lambda t: (-t[1], t[0]))


# ---------------------------------------------------------------- SQL

FULLTEXT_SQL = f"""
SELECT {COLUMNS}, ts_rank_cd(search_tsv, query) AS score
FROM jobs, websearch_to_tsquery('english', %s) AS query
WHERE is_active AND search_tsv @@ query
ORDER BY score DESC, id
LIMIT %s OFFSET %s
"""

# The inner query has ONLY "ORDER BY embedding <=> x" so the HNSW index can be used; the outer
# query adds the id tie break.
VECTOR_SQL = f"""
SELECT * FROM (
    SELECT {COLUMNS}, 1 - (embedding <=> %s) AS score
    FROM jobs
    WHERE is_active AND embedding IS NOT NULL
    ORDER BY embedding <=> %s
    LIMIT %s OFFSET %s
) AS nearest
ORDER BY score DESC, id
"""


def embed_query(model, q: str):
    """Embed the query with the model loaded at startup. Only collapse_ws was applied to q."""
    return model.encode([collapse_ws(q)], show_progress_bar=False)[0]


def apply_hnsw_settings(conn, settings) -> None:
    """Per-transaction (is_local = true, same as SET LOCAL) pgvector settings. A failing call
    raises; it is never swallowed. 'off' means: do not touch hnsw.iterative_scan."""
    conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(settings.hnsw_ef_search),))
    if settings.hnsw_iterative_scan != "off":
        conn.execute(
            "SELECT set_config('hnsw.iterative_scan', %s, true)", (settings.hnsw_iterative_scan,)
        )


def _rows(cur):
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def run_fulltext(conn, q, limit, offset):
    return _rows(conn.execute(FULLTEXT_SQL, (collapse_ws(q), limit, offset)))


def run_vector(conn, settings, vec, limit, offset):
    apply_hnsw_settings(conn, settings)
    return _rows(conn.execute(VECTOR_SQL, (vec, vec, limit, offset)))


def _item(row, modes, score):
    return {
        "id": row["id"],
        "external_id": row["external_id"],
        "title": row["title"],
        "company": row["company"],
        "location": row["location"],
        "posted_at": row["posted_at"],
        "skills": row["skills"] or [],
        "snippet": make_snippet(row["head"]),
        "score": score,
        "modes": modes,  # contributing modes with the rank in each, e.g. {"fulltext": 3}
    }


def hybrid_fuse(conn, model, settings, q: str):
    """Hybrid retrieval at the full candidate depth, shared by GET /search and POST /match.
    Returns (fused, by_id, used, note): fused = [(id, rrf_score, {mode: rank})] best first;
    by_id = {id: row}; used = the lists that returned candidates; note = why one was empty."""
    depth = settings.search_depth
    ft_rows = run_fulltext(conn, q, depth, 0)
    vec = embed_query(model, q)
    vec_rows = run_vector(conn, settings, vec, depth, 0)
    lists = {"fulltext": [r["id"] for r in ft_rows], "vector": [r["id"] for r in vec_rows]}
    used = [m for m, ids in lists.items() if ids]
    note = None
    if len(used) == 1:
        empty = "vector" if used == ["fulltext"] else "fulltext"
        note = f"{empty} returned no candidates; hybrid used {used[0]} only"
    elif not used:
        note = "neither fulltext nor vector returned candidates"
    by_id = {r["id"]: r for r in ft_rows}
    by_id.update({r["id"]: r for r in vec_rows if r["id"] not in by_id})
    return rrf(lists, settings.rrf_k), by_id, used, note


def search(pool, model, settings, params: SearchParams) -> dict:
    """Run one search. Raises DepthError if offset + limit is beyond the candidate depth."""
    check_depth(params.limit, params.offset, settings.search_depth)
    mode, q = params.mode, params.q
    note = None
    with pool.connection() as conn:
        with conn.transaction():
            if mode == Mode.fulltext:
                rows = run_fulltext(conn, q, params.limit, params.offset)
                items = [_item(r, {"fulltext": params.offset + i}, float(r["score"]))
                         for i, r in enumerate(rows, start=1)]
                used = ["fulltext"]
            elif mode == Mode.vector:
                vec = embed_query(model, q)
                rows = run_vector(conn, settings, vec, params.limit, params.offset)
                items = [_item(r, {"vector": params.offset + i}, float(r["score"]))
                         for i, r in enumerate(rows, start=1)]
                used = ["vector"]
            else:
                fused, by_id, used, note = hybrid_fuse(conn, model, settings, q)
                page = fused[params.offset: params.offset + params.limit]
                items = [_item(by_id[i], ranks, score) for i, score, ranks in page]
    return {
        "query": q,
        "requested_mode": mode.value,
        "contributing_modes": used,
        "note": note,
        "limit": params.limit,
        "offset": params.offset,
        "count": len(items),
        "results": items,
    }
