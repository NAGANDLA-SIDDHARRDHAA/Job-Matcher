"""Configuration, read only from environment variables."""
import os
from dataclasses import dataclass

from psycopg.conninfo import make_conninfo


@dataclass(frozen=True)
class Settings:
    postgres_host: str
    postgres_port: int
    postgres_db: str
    postgres_user: str
    postgres_password: str
    embedding_model: str
    pool_min_size: int
    pool_max_size: int
    search_depth: int = 50
    rrf_k: int = 60
    hnsw_ef_search: int = 100
    hnsw_iterative_scan: str = "strict_order"

    @property
    def conninfo(self) -> str:
        # make_conninfo quotes special characters in the password for us.
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=self.postgres_db,
            user=self.postgres_user,
            password=self.postgres_password,
        )


ITERATIVE_SCAN_VALUES = ("off", "strict_order", "relaxed_order")


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise RuntimeError(f"{name} must be 1 or more, got {value}")
    return value


def load_settings() -> Settings:
    password = os.environ.get("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError("POSTGRES_PASSWORD is not set")
    return Settings(
        postgres_host=os.environ.get("POSTGRES_HOST", "localhost"),
        postgres_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        postgres_db=os.environ.get("POSTGRES_DB", "jobmatcher"),
        postgres_user=os.environ.get("POSTGRES_USER", "jobmatcher"),
        postgres_password=password,
        embedding_model=os.environ.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        pool_min_size=int(os.environ.get("DB_POOL_MIN", "1")),
        pool_max_size=int(os.environ.get("DB_POOL_MAX", "5")),
        search_depth=_positive_int("SEARCH_DEPTH", 50),
        rrf_k=_positive_int("RRF_K", 60),
        hnsw_ef_search=_positive_int("HNSW_EF_SEARCH", 100),
        hnsw_iterative_scan=_iterative_scan(),
    )


def _iterative_scan() -> str:
    value = os.environ.get("HNSW_ITERATIVE_SCAN", "strict_order")
    if value not in ITERATIVE_SCAN_VALUES:
        raise RuntimeError(
            f"HNSW_ITERATIVE_SCAN must be one of {ITERATIVE_SCAN_VALUES}, got {value!r}"
        )
    return value
