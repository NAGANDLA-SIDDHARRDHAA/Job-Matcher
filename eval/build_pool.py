"""Build the labelling pool and the answer key. Read-only on the database.

    python -m eval.build_pool [--force] [--queries eval/queries.yaml] [--out-dir eval] [--seed N]

Writes:
  eval/pool.csv   what you label. ONLY: query_id, query_text, job_id, external_id, title, company,
                  location, description_excerpt. No variant, rank, score or label columns.
  eval/runs.json  the answer key: per query and variant the ordered top-10 ids and scores, plus the
                  depth-50 fulltext and vector id lists. Do not open it until labelling is finished.
Within each query the rows are shuffled with a fixed seed, so the order tells nothing about any variant.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from eval.runs import VARIANTS, compute_runs, fetch_details, pool_ids

SEED = 2024
POOL_COLUMNS = ["query_id", "query_text", "job_id", "external_id", "title", "company", "location",
                "description_excerpt"]
WARN_ABOVE = 450


def load_queries(path):
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return data["queries"]


def build_rows(runs: dict, details: dict, seed: int = SEED) -> list:
    """One dict per (query, job) in the union of the four top-10 lists. Rows of a query are
    shuffled with random.Random(f"{seed}:{query_id}"); queries keep their file order."""
    rows = []
    for qid, run in runs["queries"].items():
        ids = pool_ids(run)  # sorted first, so the shuffle depends only on the seed and the id set
        random.Random(f"{seed}:{qid}").shuffle(ids)
        for job_id in ids:
            external_id, title, company, location, excerpt = details[job_id]
            rows.append({"query_id": qid, "query_text": run["query_text"], "job_id": job_id,
                         "external_id": external_id, "title": title, "company": company or "",
                         "location": location or "", "description_excerpt": excerpt or ""})
    return rows


def pool_summary(runs: dict) -> dict:
    """Sizes and how many variants returned each pooled item (computed from the runs)."""
    per_query, multiplicity = {}, Counter()
    for qid, run in runs["queries"].items():
        counts = Counter()
        for v in VARIANTS:
            for item in run["variants"][v]:
                counts[item["id"]] += 1
        per_query[qid] = len(counts)
        multiplicity.update(counts.values())
    return {"per_query": per_query, "total": sum(per_query.values()),
            "by_variant_count": {n: multiplicity.get(n, 0) for n in (1, 2, 3, 4)}}


def write_pool(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8 correctly
        w = csv.DictWriter(f, fieldnames=POOL_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def write_runs(runs, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=1)


def format_summary(summary: dict) -> str:
    lines = ["Pool size per query:"]
    lines += [f"  {qid}: {n}" for qid, n in summary["per_query"].items()]
    lines.append(f"Total pool items: {summary['total']}")
    lines.append("Items returned by N variants: " + ", ".join(
        f"{n}: {c}" for n, c in summary["by_variant_count"].items()))
    if summary["total"] > WARN_ABOVE:
        lines.append(f"WARNING: the pool has {summary['total']} items, more than {WARN_ABOVE}. "
                     "Nothing was changed.")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", default="eval/queries.yaml")
    ap.add_argument("--out-dir", default="eval")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--force", action="store_true", help="overwrite pool.csv and runs.json even if labels.csv exists")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    pool_path, runs_path, labels_path = out / "pool.csv", out / "runs.json", out / "labels.csv"
    if labels_path.exists() and not args.force:
        print(f"REFUSED: {labels_path} exists. Rebuilding the pool could make your labels not match it. "
              "Use --force only if you really want that.", file=sys.stderr)
        return 2
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe = out / ".write_test"
        probe.write_text("x")
        probe.unlink()
    except OSError as e:
        print(f"CANNOT WRITE to {out}: {e}. If the folder is a Docker mount, see CHANGES.md.", file=sys.stderr)
        return 3

    from app.config import load_settings
    from app.db import create_pool
    from app.embeddings import load_model

    settings = load_settings()
    entries = load_queries(args.queries)
    model = load_model(settings.embedding_model)
    pool = create_pool(settings)
    try:
        runs = compute_runs(pool, model, settings, entries)
        ids = sorted({i for run in runs["queries"].values() for i in pool_ids(run)})
        with pool.connection() as conn:
            details = fetch_details(conn, ids)
    finally:
        pool.close()
    runs["seed"] = args.seed
    rows = build_rows(runs, details, args.seed)
    write_pool(rows, pool_path)
    write_runs(runs, runs_path)
    print(format_summary(pool_summary(runs)))
    print(f"Wrote {pool_path} ({len(rows)} rows) and {runs_path}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
