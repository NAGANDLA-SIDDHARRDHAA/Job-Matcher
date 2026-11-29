"""Database access: a psycopg 3 connection pool and a connectivity check. Plain SQL only."""
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from app.config import Settings


def _configure(conn):
    # Teach every pooled connection about the vector type. The pool needs the connection
    # back in the idle state, and register_vector runs a query, so commit afterwards.
    register_vector(conn)
    conn.commit()


def create_pool(settings: Settings) -> ConnectionPool:
    pool = ConnectionPool(
        settings.conninfo,
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
        configure=_configure,
        check=ConnectionPool.check_connection,  # drop dead connections before use
        open=False,
    )
    pool.open(wait=True, timeout=30)  # raises PoolTimeout if the database is unreachable
    return pool


def check_db(pool: ConnectionPool) -> bool:
    """True if a trivial query succeeds."""
    try:
        with pool.connection(timeout=3) as conn:
            return conn.execute("SELECT 1").fetchone() == (1,)
    except Exception:
        return False
