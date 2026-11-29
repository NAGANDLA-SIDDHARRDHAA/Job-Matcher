"""Configuration, read only from environment variables."""
import os
from dataclasses import dataclass, field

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
    # LLM (resume parsing). The key is hidden from repr() so it cannot leak through logs.
    llm_api_key: str = field(default="", repr=False)
    llm_model: str = "gemini-3.5-flash-lite"
    llm_base_url: str = "https://generativelanguage.googleapis.com"
    llm_timeout: float = 20.0  # seconds, one HTTP attempt
    llm_total_timeout: float = 45.0  # seconds, whole /profile request (all attempts and sleeps)
    llm_max_attempts: int = 3  # per call
    llm_max_chars: int = 12000  # sent to the LLM, applied AFTER redaction
    llm_retry_after_cap: float = 10.0  # seconds; a longer Retry-After goes straight to the fallback
    llm_backoff_base: float = 1.0  # seconds; delay before retry n is random(0, base * 2**(n-1))
    llm_backoff_max: float = 8.0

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


def _positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    value = float(raw) if raw else default
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than 0, got {value}")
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
        llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
        # docker-compose passes empty strings for unset variables, so empty means "default".
        llm_model=os.environ.get("LLM_MODEL", "").strip() or "gemini-3.5-flash-lite",
        llm_base_url=(os.environ.get("LLM_BASE_URL", "").strip()
                      or "https://generativelanguage.googleapis.com").rstrip("/"),
        llm_timeout=_positive_float("LLM_TIMEOUT", 20.0),
        llm_total_timeout=_positive_float("LLM_TOTAL_TIMEOUT", 45.0),
        llm_max_attempts=_positive_int("LLM_MAX_ATTEMPTS", 3),
        llm_max_chars=_positive_int("LLM_MAX_CHARS", 12000),
        llm_retry_after_cap=_positive_float("LLM_RETRY_AFTER_CAP", 10.0),
        llm_backoff_base=_positive_float("LLM_BACKOFF_BASE", 1.0),
        llm_backoff_max=_positive_float("LLM_BACKOFF_MAX", 8.0),
    )


def _iterative_scan() -> str:
    value = os.environ.get("HNSW_ITERATIVE_SCAN", "strict_order")
    if value not in ITERATIVE_SCAN_VALUES:
        raise RuntimeError(
            f"HNSW_ITERATIVE_SCAN must be one of {ITERATIVE_SCAN_VALUES}, got {value!r}"
        )
    return value
