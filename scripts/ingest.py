import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, List
import numpy as np
from src.config import settings
from src.db.connection import get_db_connection, check_db_health, run_migration_script
from src.search.embeddings import get_embeddings_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _parse_timestamp(raw_ts: Any) -> str:
    """Normalizes string or epoch-ms timestamps into ISO-8601 strings for PostgreSQL."""
    if not raw_ts:
        return datetime.now(timezone.utc).isoformat()
    s = str(raw_ts).strip()
    if s.isdigit() and len(s) >= 10:
        val = int(s)
        if val > 1e12:
            val = val / 1000.0
        return datetime.fromtimestamp(val, tz=timezone.utc).isoformat()
    return s


def ingest_real_jobs(data_file: str = "scripts/data/real_jobs.json") -> bool:
    """Ingests real, live ATS and public API job postings into PostgreSQL."""
    logger.info(f"Checking database connectivity at {settings.sync_database_url}...")

    if not check_db_health():
        logger.warning(
            "PostgreSQL is currently unreachable or the pgvector extension is not active.\n"
            "--> Run: 'docker compose up -d' then re-run: 'python -m scripts.ingest'"
        )
        return False

    logger.info("Applying database migrations...")
    run_migration_script("src/db/schema.sql")

    logger.info(f"Loading real jobs from {data_file}...")
    with open(data_file, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    raw_jobs: List[Dict[str, Any]] = data.get("jobs", [])

    # Build normalized companies table entries from real jobs
    company_id_by_name: Dict[str, str] = {}
    companies: List[Dict[str, Any]] = []
    prepared_jobs: List[Dict[str, Any]] = []

    for j in raw_jobs:
        comp_name = (j.get("company_name") or "Unknown").strip()
        comp_key = comp_name.lower()
        if comp_key not in company_id_by_name:
            cid = str(uuid.uuid4())
            company_id_by_name[comp_key] = cid
            companies.append({
                "id": cid,
                "name": comp_name[:255],
                "domain": None,
                "is_verified": True,
                "trust_score": 0.85,
            })

        prepared_jobs.append({
            "id": j["id"],
            "company_id": company_id_by_name[comp_key],
            "title": (j.get("title") or "")[:255],
            "description": j.get("description") or "",
            "location": (j.get("location") or "Remote")[:100],
            "work_mode": (j.get("work_mode") or "onsite")[:20],
            "raw_stipend_text": (j.get("raw_stipend_text") or "Not disclosed")[:255],
            "min_stipend": int(j.get("min_stipend") or 0),
            "max_stipend": int(j.get("max_stipend") or 0),
            "stipend_type": (j.get("stipend_type") or "unspecified")[:30],
            "skills": j.get("skills") or [],
            "batch_eligible": j.get("batch_eligible") or [2024, 2025, 2026],
            "repost_count": int(j.get("repost_count") or 0),
            "application_url": j.get("application_url"),
            "source": (j.get("source") or "")[:50],
            "posted_at": _parse_timestamp(j.get("posted_at")),
        })

    logger.info(f"Generating 1536-dim dense embeddings for {len(prepared_jobs)} jobs...")
    embed_texts = [
        f"{j['title']} | {j['location']} ({j['work_mode']}) | {', '.join(j['skills'])} | {j['description'][:600]}"
        for j in prepared_jobs
    ]
    embeddings = get_embeddings_batch(embed_texts, batch_size=80)
    for j, vec in zip(prepared_jobs, embeddings):
        j["embedding"] = np.array(vec, dtype=np.float32)

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            logger.info(f"Ingesting {len(companies)} real companies...")
            cur.executemany(
                """
                INSERT INTO companies (id, name, domain, is_verified, trust_score)
                VALUES (%(id)s, %(name)s, %(domain)s, %(is_verified)s, %(trust_score)s)
                ON CONFLICT (id) DO NOTHING;
                """,
                companies,
            )
            conn.commit()

            logger.info(f"Ingesting {len(prepared_jobs)} real jobs with pgvector embeddings in batches...")
            cur.execute("DROP INDEX IF EXISTS idx_jobs_embedding_hnsw;")
            conn.commit()
            batch_size = 100
            for i in range(0, len(prepared_jobs), batch_size):
                batch = prepared_jobs[i:i + batch_size]
                cur.executemany(
                    """
                    INSERT INTO jobs (
                        id, company_id, title, description, location, work_mode,
                        raw_stipend_text, min_stipend, max_stipend, stipend_type,
                        skills, batch_eligible, repost_count, application_url, source,
                        posted_at, embedding
                    ) VALUES (
                        %(id)s, %(company_id)s, %(title)s, %(description)s, %(location)s, %(work_mode)s,
                        %(raw_stipend_text)s, %(min_stipend)s, %(max_stipend)s, %(stipend_type)s,
                        %(skills)s, %(batch_eligible)s, %(repost_count)s, %(application_url)s, %(source)s,
                        %(posted_at)s, %(embedding)s
                    )
                    ON CONFLICT (id) DO NOTHING;
                    """,
                    batch,
                )
                conn.commit()
                logger.info(f"Ingested batch {i // batch_size + 1} ({min(i + batch_size, len(prepared_jobs))}/{len(prepared_jobs)})")

            logger.info("Building pgvector HNSW index on jobs.embedding...")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);")
            conn.commit()

        conn.commit()
        logger.info(f"Successfully ingested {len(prepared_jobs)} real jobs across {len(companies)} companies.")
        return True

    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to ingest data into PostgreSQL: {e}")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    if not ingest_real_jobs():
        sys.exit(0)
