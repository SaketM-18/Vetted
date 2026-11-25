import logging
import re
import uuid
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.db.connection import check_db_health, get_db_connection
from src.search.embeddings import get_embedding

logger = logging.getLogger(__name__)


class EvidenceRAGStore:
    """
    Stores and retrieves company/listing evidence chunks.
    Uses PostgreSQL + pgvector (tsvector + HNSW cosine) when Docker Postgres is active,
    with an automatic in-memory TF-IDF fallback when Postgres is offline.
    """

    def __init__(self, cache_ttl_hours: int = 24):
        self.cache_ttl_hours = cache_ttl_hours
        self._local_cache: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _normalize_company(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", (name or "unknown").lower()) or "unknown"

    def upsert_evidence(
        self,
        company_name: str,
        domain: Optional[str],
        github_org: Optional[str],
        ats_source: Optional[str],
        chunks: List[Dict[str, Any]],
    ) -> None:
        """Persists evidence chunks into PostgreSQL + pgvector (or local cache)."""
        norm_name = self._normalize_company(company_name)

        # Always keep local cache updated for fast fallback
        self._local_cache[norm_name] = {
            "company_name": company_name,
            "domain": domain,
            "github_org": github_org,
            "ats_source": ats_source,
            "chunks": chunks,
            "cached_at": datetime.now(timezone.utc),
        }

        if not check_db_health() or not chunks:
            return

        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    profile_id = str(uuid.uuid4())
                    cur.execute(
                        """
                        INSERT INTO company_profiles (id, company_name, normalized_name, domain, github_org, ats_source, last_crawled_at)
                        VALUES (%s, %s, %s, %s, %s, %s, NOW())
                        ON CONFLICT (normalized_name) DO UPDATE SET
                            domain = COALESCE(EXCLUDED.domain, company_profiles.domain),
                            github_org = COALESCE(EXCLUDED.github_org, company_profiles.github_org),
                            ats_source = COALESCE(EXCLUDED.ats_source, company_profiles.ats_source),
                            last_crawled_at = NOW()
                        RETURNING id;
                        """,
                        (profile_id, company_name, norm_name, domain, github_org, ats_source),
                    )
                    row = cur.fetchone()
                    actual_profile_id = row["id"] if row else profile_id

                    # Replace stale chunks for this company
                    cur.execute("DELETE FROM evidence_chunks WHERE company_profile_id = %s;", (actual_profile_id,))

                    for ch in chunks:
                        emb = np.array(get_embedding(ch["content"]), dtype=np.float32)
                        cur.execute(
                            """
                            INSERT INTO evidence_chunks (id, company_profile_id, source_type, source_url, chunk_index, content, embedding)
                            VALUES (%s, %s, %s, %s, %s, %s, %s);
                            """,
                            (
                                str(uuid.uuid4()),
                                actual_profile_id,
                                ch["source_type"],
                                ch.get("source_url"),
                                ch["chunk_index"],
                                ch["content"],
                                emb,
                            ),
                        )
                conn.commit()
        except Exception as e:
            logger.warning(f"Postgres evidence upsert failed ({e}), kept in local cache.")

    def retrieve(self, company_name: str, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        """Retrieves top-k relevant evidence chunks via pgvector + FTS (or TF-IDF fallback)."""
        norm_name = self._normalize_company(company_name)

        if check_db_health():
            try:
                q_emb = np.array(get_embedding(query), dtype=np.float32)
                with get_db_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT ec.source_type, ec.source_url, ec.content,
                                   (1 - (ec.embedding <=> %s)) AS sim_score
                            FROM evidence_chunks ec
                            JOIN company_profiles cp ON cp.id = ec.company_profile_id
                            WHERE cp.normalized_name = %s
                            ORDER BY ec.embedding <=> %s ASC
                            LIMIT %s;
                            """,
                            (q_emb, norm_name, q_emb, top_k),
                        )
                        rows = cur.fetchall()
                        if rows:
                            return [
                                {
                                    "source_type": r["source_type"],
                                    "source_url": r["source_url"],
                                    "content": r["content"],
                                    "score": round(float(r["sim_score"]), 4),
                                }
                                for r in rows
                            ]
            except Exception as e:
                logger.warning(f"Postgres evidence retrieval failed ({e}), using local fallback.")

        cached = self._local_cache.get(norm_name, {})
        chunks = cached.get("chunks", [])
        if not chunks:
            return []

        if len(chunks) <= top_k:
            return [
                {
                    "source_type": c["source_type"],
                    "source_url": c.get("source_url"),
                    "content": c["content"],
                    "score": 1.0,
                }
                for c in chunks
            ]

        texts = [c["content"] for c in chunks]
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(texts)
        q_v = vec.transform([query])
        scores = (mat @ q_v.T).toarray().ravel()
        top_idx = np.argsort(-scores, kind="stable")[:top_k]
        return [
            {
                "source_type": chunks[i]["source_type"],
                "source_url": chunks[i].get("source_url"),
                "content": chunks[i]["content"],
                "score": round(float(scores[i]), 4),
            }
            for i in top_idx
        ]


evidence_store = EvidenceRAGStore()
