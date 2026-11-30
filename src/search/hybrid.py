import json
import logging
import math
import os
import re
import time
from collections import Counter
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.db.connection import check_db_health, get_db_connection
from src.search.embeddings import get_embedding

logger = logging.getLogger(__name__)

# Tight acronym & Indian city synonym map (avoid broad terms that dilute BM25)
TECH_SYNONYMS: Dict[str, List[str]] = {
    "ml": ["machine", "learning"],
    "dl": ["deep", "learning"],
    "k8s": ["kubernetes"],
    "postgres": ["postgresql"],
    "postgresql": ["postgres"],
    "go": ["golang"],
    "golang": ["go"],
    "js": ["javascript"],
    "ts": ["typescript"],
    "nextjs": ["next.js"],
    "next.js": ["nextjs"],
    "blr": ["bengaluru", "bangalore"],
    "bangalore": ["bengaluru"],
    "bengaluru": ["bangalore"],
    "gurgaon": ["gurugram"],
    "gurugram": ["gurgaon"],
}


def expand_query_terms(query: str) -> List[str]:
    """Tokenizes query and expands common CS & Indian city synonyms."""
    raw_tokens = re.findall(r"[a-z0-9\.\+#]+", query.lower())
    expanded: List[str] = []
    seen = set()
    for tok in raw_tokens:
        if len(tok) < 2 and tok not in {"c", "r"}:
            continue
        if tok not in seen:
            expanded.append(tok)
            seen.add(tok)
        for syn in TECH_SYNONYMS.get(tok, []):
            if syn not in seen:
                expanded.append(syn)
                seen.add(syn)
    return expanded


class HybridSearchEngine:
    """
    Hybrid Search Engine combining BM25 Keyword Scoring (with field weights &
    synonym expansion) and Dense LSA Semantic Embeddings (TF-IDF + TruncatedSVD)
    via Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, data_path: Optional[str] = None):
        self.data_path = data_path or "scripts/data/real_jobs.json"
        self.jobs: List[Dict[str, Any]] = []
        self.job_embeddings: Optional[np.ndarray] = None
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.svd_model: Optional[TruncatedSVD] = None

        # BM25 index structures
        self._doc_term_freqs: List[Counter] = []
        self._doc_lengths: List[int] = []
        self._avg_doc_len: float = 1.0
        self._idf: Dict[str, float] = {}

        self.use_database = False
        self._initialize()

    def add_jobs(self, new_jobs: List[Dict[str, Any]]) -> int:
        """Adds new jobs to the live index and refreshes BM25 & TF-IDF vectors."""
        existing_keys = {
            j.get("application_url") or j.get("id") for j in self.jobs
        }
        added = 0
        for j in new_jobs:
            key = j.get("application_url") or j.get("id")
            if key not in existing_keys:
                self.jobs.append(j)
                existing_keys.add(key)
                added += 1
        if added > 0:
            self.job_embeddings = None
            self._build_bm25_index()
            self._ensure_local_embeddings()
        return added

    def _initialize(self):
        """Check DB availability and load in-memory corpus."""
        if check_db_health():
            logger.info("HybridSearchEngine: Connected to PostgreSQL with pgvector.")
            self.use_database = True

        if os.path.exists(self.data_path):
            with open(self.data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.jobs = data.get("jobs", [])
                logger.info(f"Loaded {len(self.jobs)} jobs into search engine.")
            self._build_bm25_index()
            self._ensure_local_embeddings()
        else:
            logger.warning(f"Data file {self.data_path} not found.")

    def _job_to_weighted_tokens(self, job: Dict[str, Any]) -> List[str]:
        """Builds field-weighted token list (Title x3, Skills x3, Location x2, Desc x1)."""
        title_tokens = re.findall(r"[a-z0-9\.\+#]+", job.get("title", "").lower())
        skill_tokens = re.findall(r"[a-z0-9\.\+#]+", " ".join(job.get("skills", [])).lower())
        loc_tokens = re.findall(r"[a-z0-9\.\+#]+", f"{job.get('location', '')} {job.get('work_mode', '')}".lower())
        desc_tokens = re.findall(r"[a-z0-9\.\+#]+", job.get("description", "").lower())
        return (title_tokens * 3) + (skill_tokens * 3) + (loc_tokens * 2) + desc_tokens

    def _build_bm25_index(self):
        """Precomputes IDF and term frequencies for BM25 ranking."""
        if not self.jobs:
            return
        n_docs = len(self.jobs)
        df: Counter = Counter()
        self._doc_term_freqs = []
        self._doc_lengths = []

        for job in self.jobs:
            tokens = self._job_to_weighted_tokens(job)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf.keys():
                df[term] += 1

        self._avg_doc_len = sum(self._doc_lengths) / max(n_docs, 1)
        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _ensure_local_embeddings(self):
        """Fits L2-normalized TF-IDF (unigram + bigram) vectors over the job corpus."""
        if self.job_embeddings is not None or not self.jobs:
            return

        corpus = [
            f"{j.get('title', '')} {j.get('title', '')} {' '.join(j.get('skills', []))} "
            f"{j.get('location', '')} {j.get('work_mode', '')} {j.get('description', '')}"
            for j in self.jobs
        ]
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
            stop_words="english"
        )
        self.job_embeddings = self.tfidf_vectorizer.fit_transform(corpus)

    def search_keyword_local(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Computes BM25 (k1=1.5, b=0.75) with synonym expansion over weighted fields."""
        terms = expand_query_terms(query)
        if not terms or not self.jobs:
            return []

        k1 = 1.5
        b = 0.75
        scored_jobs = []

        for idx, job in enumerate(self.jobs):
            tf_map = self._doc_term_freqs[idx]
            doc_len = self._doc_lengths[idx]
            score = 0.0

            for term in terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                score += idf * ((tf * (k1 + 1.0)) / denom)

            if score > 0:
                scored_jobs.append((score, job))

        scored_jobs.sort(key=lambda x: x[0], reverse=True)
        return [{"job": item[1], "keyword_score": round(item[0], 4)} for item in scored_jobs[:limit]]

    def search_vector_local(self, query: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Computes normalized TF-IDF cosine similarity over job listings."""
        self._ensure_local_embeddings()
        if self.job_embeddings is None or self.tfidf_vectorizer is None or not self.jobs:
            return []

        expanded_query = " ".join(expand_query_terms(query)) or query
        q_vec = self.tfidf_vectorizer.transform([expanded_query])
        scores = (self.job_embeddings @ q_vec.T).toarray().ravel()
        top_indices = np.argsort(-scores, kind="stable")[:limit]

        return [
            {"job": self.jobs[idx], "vector_score": float(scores[idx])}
            for idx in top_indices
        ]

    def _passes_filters(
        self,
        job: Dict[str, Any],
        min_stipend: int = 0,
        location: Optional[str] = None,
        work_mode: Optional[str] = None,
        exclude_unpaid: bool = False,
        intern_only: bool = False,
    ) -> bool:
        if intern_only:
            title_l = job.get("title", "").lower()
            if not re.search(r"\b(?:intern|internship|internships|apprentice|trainee)\b", title_l):
                return False
        if exclude_unpaid and job.get("stipend_type") == "unpaid":
            return False
        if min_stipend > 0 and job.get("max_stipend", 0) < min_stipend:
            return False
        if work_mode and job.get("work_mode") != work_mode.lower():
            return False
        if location and location.lower() != "all":
            loc_clean = location.lower()
            job_loc = job.get("location", "").lower()

            if loc_clean in {"india", "india_remote", "india & remote"}:
                india_terms = (
                    "india", "bengaluru", "bangalore", "gurugram", "gurgaon",
                    "hyderabad", "pune", "mumbai", "noida", "delhi", "chennai",
                    "kolkata", "ahmedabad", "kochi"
                )
                is_india = any(t in job_loc for t in india_terms)
                is_global_remote = (
                    job.get("work_mode") == "remote"
                    and job_loc in {"remote", "anywhere", "worldwide", "global"}
                )
                if not (is_india or is_global_remote):
                    return False
            else:
                loc_aliases = {loc_clean} | set(TECH_SYNONYMS.get(loc_clean, []))
                if not any(alias in job_loc for alias in loc_aliases) and job_loc != "remote":
                    return False
        return True

    def search_hybrid_postgres(
        self,
        query: str,
        min_stipend: int = 0,
        location: Optional[str] = None,
        work_mode: Optional[str] = None,
        exclude_unpaid: bool = False,
        intern_only: bool = False,
        k: int = 60,
        limit: int = 10,
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Executes native PostgreSQL 16 Hybrid Search combining:
          1. GIN tsvector full-text search (ts_rank_cd)
          2. HNSW pgvector dense cosine distance (<=>)
          3. SQL Reciprocal Rank Fusion (RRF)
        Returns None if Postgres is unavailable or has no embedded rows.
        """
        now = time.monotonic()
        cached_ok = getattr(self, "_pg_health_ok", None)
        cached_at = getattr(self, "_pg_health_checked_at", 0.0)
        if cached_ok is None or (now - cached_at) > 30.0:
            cached_ok = check_db_health()
            self._pg_health_ok = cached_ok
            self._pg_health_checked_at = now
        if not cached_ok:
            return None

        conn = None
        try:
            conn = get_db_connection()
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM jobs WHERE embedding IS NOT NULL;")
                row_cnt = cur.fetchone()
                embedded_count = row_cnt["cnt"] if isinstance(row_cnt, dict) else row_cnt[0]
                if embedded_count == 0:
                    return None

                qvec = np.array(get_embedding(query), dtype=np.float32)
                expanded_q = " ".join(expand_query_terms(query)) or query

                cur.execute(
                    """
                    WITH bm25 AS (
                        SELECT j.id,
                               ROW_NUMBER() OVER (
                                   ORDER BY ts_rank_cd(j.search_vector, websearch_to_tsquery('english', %(query)s)) DESC
                               ) AS rank
                        FROM jobs j
                        WHERE j.search_vector @@ websearch_to_tsquery('english', %(query)s)
                        LIMIT 200
                    ),
                    vec AS (
                        SELECT j.id,
                               ROW_NUMBER() OVER (ORDER BY j.embedding <=> %(qvec)s ASC) AS rank
                        FROM jobs j
                        WHERE j.embedding IS NOT NULL
                        LIMIT 200
                    ),
                    fused AS (
                        SELECT COALESCE(b.id, v.id) AS id,
                               b.rank AS bm25_rank,
                               v.rank AS vector_rank,
                               (COALESCE(1.0 / (%(k)s + b.rank), 0.0) + COALESCE(1.0 / (%(k)s + v.rank), 0.0)) AS rrf_score
                        FROM bm25 b
                        FULL OUTER JOIN vec v ON b.id = v.id
                    )
                    SELECT j.id::text AS id, c.name AS company_name, j.title, j.description, j.location, j.work_mode,
                           j.raw_stipend_text, j.min_stipend, j.max_stipend, j.stipend_type,
                           j.skills, j.batch_eligible, j.repost_count, j.posted_at::text AS posted_at,
                           j.application_url, j.source,
                           f.bm25_rank, f.vector_rank, f.rrf_score
                    FROM fused f
                    JOIN jobs j ON j.id = f.id
                    JOIN companies c ON c.id = j.company_id
                    ORDER BY f.rrf_score DESC
                    LIMIT 250;
                    """,
                    {"query": expanded_q, "qvec": qvec, "k": k},
                )
                rows = cur.fetchall()

            fused_results: List[Dict[str, Any]] = []
            for row in rows:
                job = {
                    "id": row["id"],
                    "company_name": row["company_name"],
                    "title": row["title"],
                    "description": row["description"],
                    "location": row["location"],
                    "work_mode": row["work_mode"],
                    "raw_stipend_text": row["raw_stipend_text"],
                    "min_stipend": row["min_stipend"],
                    "max_stipend": row["max_stipend"],
                    "stipend_type": row["stipend_type"],
                    "skills": list(row["skills"] or []),
                    "batch_eligible": list(row["batch_eligible"] or []),
                    "repost_count": row["repost_count"],
                    "posted_at": row["posted_at"] or "",
                    "application_url": row["application_url"],
                    "source": row["source"],
                }
                if not self._passes_filters(
                    job,
                    min_stipend=min_stipend,
                    location=location,
                    work_mode=work_mode,
                    exclude_unpaid=exclude_unpaid,
                    intern_only=intern_only,
                ):
                    continue

                fused_results.append({
                    "job": job,
                    "rrf_score": round(float(row["rrf_score"]), 6),
                    "bm25_rank": int(row["bm25_rank"]) if row["bm25_rank"] is not None else None,
                    "vector_rank": int(row["vector_rank"]) if row["vector_rank"] is not None else None,
                    "has_red_flags": (
                        job.get("stipend_type") in ["unpaid", "performance_based"]
                        or job.get("repost_count", 0) > 10
                    ),
                })
                if len(fused_results) >= limit:
                    break

            self.last_backend = "postgres_pgvector"
            return fused_results
        except Exception as e:
            logger.warning(f"PostgreSQL pgvector hybrid search failed ({e}); falling back to local index.")
            return None
        finally:
            if conn:
                conn.close()

    def search_hybrid(
        self,
        query: str,
        min_stipend: int = 0,
        location: Optional[str] = None,
        work_mode: Optional[str] = None,
        exclude_unpaid: bool = False,
        intern_only: bool = False,
        k: int = 60,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Executes hybrid search using Reciprocal Rank Fusion (RRF).
        Uses native PostgreSQL 16 (tsvector + pgvector HNSW) when available,
        falling back gracefully to in-memory BM25 + TF-IDF LSA.
        """
        pg_results = self.search_hybrid_postgres(
            query=query,
            min_stipend=min_stipend,
            location=location,
            work_mode=work_mode,
            exclude_unpaid=exclude_unpaid,
            intern_only=intern_only,
            k=k,
            limit=limit,
        )
        if pg_results is not None:
            return pg_results

        self.last_backend = "local_memory"
        bm25_results = self.search_keyword_local(query, limit=150)
        vector_results = self.search_vector_local(query, limit=150)

        bm25_ranks: Dict[str, int] = {}
        bm25_job_map: Dict[str, Dict[str, Any]] = {}
        for rank, item in enumerate(bm25_results):
            jid = item["job"]["id"]
            bm25_ranks[jid] = rank + 1
            bm25_job_map[jid] = item["job"]

        vector_ranks: Dict[str, int] = {}
        vector_job_map: Dict[str, Dict[str, Any]] = {}
        for rank, item in enumerate(vector_results):
            jid = item["job"]["id"]
            vector_ranks[jid] = rank + 1
            vector_job_map[jid] = item["job"]

        all_candidate_ids = set(bm25_ranks.keys()).union(set(vector_ranks.keys()))

        fused_results = []
        for jid in all_candidate_ids:
            job = bm25_job_map.get(jid) or vector_job_map.get(jid)
            if not job:
                continue

            if not self._passes_filters(
                job,
                min_stipend=min_stipend,
                location=location,
                work_mode=work_mode,
                exclude_unpaid=exclude_unpaid,
                intern_only=intern_only,
            ):
                continue

            rank_b = bm25_ranks.get(jid, 1000)
            rank_v = vector_ranks.get(jid, 1000)
            rrf_score = (1.0 / (k + rank_b)) + (1.0 / (k + rank_v))

            fused_results.append({
                "job": job,
                "rrf_score": round(rrf_score, 6),
                "bm25_rank": rank_b if rank_b <= len(bm25_results) else None,
                "vector_rank": rank_v if rank_v <= len(vector_results) else None,
                "has_red_flags": (
                    job.get("stipend_type") in ["unpaid", "performance_based"]
                    or job.get("repost_count", 0) > 10
                )
            })

        # Sort descending by RRF score, preferring verified jobs without red flags on ties
        fused_results.sort(key=lambda x: (x["rrf_score"], not x["has_red_flags"]), reverse=True)
        return fused_results[:limit]


# Global singleton instance
hybrid_engine = HybridSearchEngine()
