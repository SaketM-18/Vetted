import logging
from typing import Generator
import psycopg
from psycopg.rows import dict_row
from pgvector.psycopg import register_vector
from src.config import settings

logger = logging.getLogger(__name__)


def get_db_connection() -> psycopg.Connection:
    """Create and return a configured PostgreSQL connection with pgvector registered."""
    try:
        conn = psycopg.connect(
            settings.sync_database_url,
            row_factory=dict_row,
            autocommit=False
        )
        # Register pgvector type handler
        register_vector(conn)
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        raise


import time

_LAST_HEALTH_CHECK_TIME = 0.0
_CACHED_HEALTH_RESULT = False
_HEALTH_CACHE_TTL = 30.0  # seconds


def check_db_health(timeout_seconds: int = 5) -> bool:
    """Check whether PostgreSQL and the vector extension are reachable and active, with TTL cache."""
    global _LAST_HEALTH_CHECK_TIME, _CACHED_HEALTH_RESULT
    now = time.time()
    if now - _LAST_HEALTH_CHECK_TIME < _HEALTH_CACHE_TTL:
        return _CACHED_HEALTH_RESULT

    _LAST_HEALTH_CHECK_TIME = now
    try:
        with psycopg.connect(
            settings.sync_database_url,
            connect_timeout=timeout_seconds,
            autocommit=True,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
                row = cur.fetchone()
                _CACHED_HEALTH_RESULT = row is not None
                return _CACHED_HEALTH_RESULT
    except Exception as e:
        logger.warning(f"Database health check failed: {e}")
        _CACHED_HEALTH_RESULT = False
        return False


def run_migration_script(sql_file_path: str = "src/db/schema.sql") -> None:
    """Execute the schema.sql DDL to initialize or reset tables and indexes."""
    with open(sql_file_path, "r", encoding="utf-8") as f:
        sql = f.read()

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()
    logger.info(f"Successfully applied database schema from {sql_file_path}")
