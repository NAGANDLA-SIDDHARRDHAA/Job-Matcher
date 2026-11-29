"""Load a jobs CSV into the database. Run inside the app container:

    docker compose run --rm app python scripts/load_data.py [path] [--stale-days N]

Thin command-line wrapper: the logic lives in app/ingestion.py.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `import app` works

from app.config import load_settings  # noqa: E402
from app.db import create_pool  # noqa: E402
from app.embeddings import load_model, make_embedder  # noqa: E402
from app.ingestion import SOURCE, DuplicateIdError, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", nargs="?", default="data/sample/batch_a.csv")
    ap.add_argument("--stale-days", type=int, default=int(os.environ.get("STALE_DAYS", "14")),
                    help="expire jobs not seen for N days (0 = not seen in this run). Default 14.")
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None,
                    help="only read the first N rows (expiry is skipped)")
    args = ap.parse_args()
    if not Path(args.path).exists():
        sys.exit(f"File not found: {args.path}")

    settings = load_settings()
    print(f"loading {args.path} (source={SOURCE}, stale_days={args.stale_days}, "
          f"chunk_size={args.chunk_size}, limit={args.limit})")
    model = load_model(settings.embedding_model)
    pool = create_pool(settings)
    try:
        s = run(pool, args.path, make_embedder(model), stale_days=args.stale_days,
                chunk_size=args.chunk_size, limit=args.limit)
    except DuplicateIdError as e:
        sys.exit(f"ERROR: {e}")
    finally:
        pool.close()

    sec = s.seconds
    print("--- summary ---")
    print(f"rows read:   {s.rows_read}   skipped (empty id/title/description): {s.skipped}")
    print(f"inserted:    {s.inserted}")
    print(f"updated:     {s.updated}")
    print(f"unchanged:   {s.unchanged}")
    print(f"reactivated: {s.reactivated}")
    print(f"embedded:    {s.embedded}")
    print(f"active jobs: {s.active_before_expiry} before expiry, {s.active_after_expiry} after")
    if s.expiry_skipped_reason:
        print(f"expired:     skipped ({s.expiry_skipped_reason})")
    else:
        print(f"expired:     {s.expired}")
    print(f"timing (s):  total {sec['total']:.1f} | prepare {sec.get('prepare', 0):.1f} | "
          f"embed {sec.get('embed', 0):.1f} | db {sec.get('db', 0):.1f}")


if __name__ == "__main__":
    main()
