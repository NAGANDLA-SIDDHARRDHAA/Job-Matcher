"""Compute the four variants for every evaluation query from the database (read-only).

The retrieval and reranking code is imported from the application, never copied:
  fulltext        app.search.run_fulltext          top 10
  vector          app.search.run_vector            top 10
  hybrid          app.search.hybrid_fuse (depth 50) top 10
  hybrid_rerank   app.rerank.rerank on the same 50 hybrid candidates, top 10
Nothing here writes to the database.
"""
import statistics

from app.match import MatchProfileIn, profile_from_json, profile_from_query, profile_query
from app.rerank import rerank
from app.search import _item, embed_query, hybrid_fuse, run_fulltext, run_vector

VARIANTS = ("fulltext", "vector", "hybrid", "hybrid_rerank")
TOP = 10


def config_snapshot(settings) -> dict:
    return {
        "w_hybrid": settings.w_hybrid, "w_skills": settings.w_skills, "w_recency": settings.w_recency,
        "w_location": settings.w_location, "recency_half_life_days": settings.recency_half_life_days,
        "rrf_k": settings.rrf_k, "search_depth": settings.search_depth,
        "match_query_variant": settings.match_query_variant,
        "reference_date": settings.reference_date.isoformat(),
        "embedding_model": settings.embedding_model,
    }


def entry_profile(entry):
    """The profile used for hybrid_rerank: plain entries use profile_from_query, profile entries go
    through the same canonical_skill mapping as POST /match."""
    if entry["kind"] == "plain":
        return profile_from_query(entry["query"])
    return profile_from_json(MatchProfileIn(
        target_roles=entry["target_roles"], skills=entry["skills"],
        preferred_locations=entry["preferred_locations"]))


def pool_query_text(entry) -> str:
    """The text the labeller sees. No variant, rank or score information."""
    if entry["kind"] == "plain":
        return entry["query"]
    skills = ", ".join(entry["skills"]) or "(none)"
    return f"Target roles: {', '.join(entry['target_roles'])} | Skills: {skills} | (ignore location)"


def retrieval_query(entry, profile, settings) -> str:
    """Same text for fulltext, vector and hybrid, as the frozen rule says."""
    if entry["kind"] == "plain":
        return entry["query"]
    return profile_query(profile, settings.match_query_variant)


def _ids_in_order(fused, mode):
    ranked = [(ranks[mode], i) for i, _, ranks in fused if mode in ranks]
    return [i for _, i in sorted(ranked)]


def description_lengths(conn, ids):
    if not ids:
        return {}
    rows = conn.execute("SELECT id, length(description) FROM jobs WHERE id = ANY(%s)", (list(ids),)).fetchall()
    return dict(rows)


def run_query(conn, model, settings, entry) -> dict:
    """All variants for one entry, using one connection and one transaction (read-only)."""
    profile = entry_profile(entry)
    q = retrieval_query(entry, profile, settings)
    ft = run_fulltext(conn, q, TOP, 0)
    vec = run_vector(conn, settings, embed_query(model, q), TOP, 0)
    fused, by_id, used, note = hybrid_fuse(conn, model, settings, q)
    candidates = [_item(by_id[i], ranks, score) for i, score, ranks in fused]
    reranked = rerank(candidates, profile, settings, settings.reference_date)
    ft50 = _ids_in_order(fused, "fulltext")
    vec50 = _ids_in_order(fused, "vector")
    lengths = description_lengths(conn, set(ft50) | set(vec50))

    def med(ids):
        values = [lengths[i] for i in ids if i in lengths]
        return statistics.median(values) if values else None

    return {
        "kind": entry["kind"],
        "query_text": pool_query_text(entry),
        "retrieval_query": q,
        "note": note,
        "variants": {
            "fulltext": [{"id": r["id"], "score": float(r["score"])} for r in ft],
            "vector": [{"id": r["id"], "score": float(r["score"])} for r in vec],
            "hybrid": [{"id": i, "score": float(s)} for i, s, _ in fused[:TOP]],
            "hybrid_rerank": [{"id": r["id"], "score": float(r["final_score"])} for r in reranked[:TOP]],
        },
        "fulltext_ids_depth": ft50,
        "vector_ids_depth": vec50,
        "median_description_chars": {"fulltext": med(ft50), "vector": med(vec50)},
    }


def compute_runs(pool, model, settings, entries) -> dict:
    out = {}
    with pool.connection() as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            for e in entries:
                out[e["id"]] = run_query(conn, model, settings, e)
    return {"config": config_snapshot(settings), "queries": out}


def pool_ids(query_run) -> list:
    """Union of the four top-10 lists, ids sorted ascending (a stable base order)."""
    return sorted({item["id"] for v in VARIANTS for item in query_run["variants"][v]})


def fetch_details(conn, ids):
    """id -> (external_id, title, company, location, first 800 characters of the stored description)."""
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT id, external_id, title, company, location, left(description, 800) FROM jobs WHERE id = ANY(%s)",
        (list(ids),)).fetchall()
    return {r[0]: r[1:] for r in rows}
