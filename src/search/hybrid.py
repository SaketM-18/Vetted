import json
import logging
import math
import os
import re
from collections import Counter
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.db.connection import check_db_health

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
        RRF Score(d) = 1 / (k + rank_bm25(d)) + 1 / (k + rank_vector(d))
        """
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

            # Hard Constraint Filters
            if intern_only:
                title_l = job.get("title", "").lower()
                if "intern" not in title_l and "apprentice" not in title_l and "trainee" not in title_l:
                    continue
            if exclude_unpaid and job.get("stipend_type") == "unpaid":
                continue
            if min_stipend > 0 and job.get("max_stipend", 0) < min_stipend:
                continue
            if work_mode and job.get("work_mode") != work_mode.lower():
                continue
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
                        continue
                else:
                    # Normalize bangalore <-> bengaluru, gurgaon <-> gurugram
                    loc_aliases = {loc_clean} | set(TECH_SYNONYMS.get(loc_clean, []))
                    if not any(alias in job_loc for alias in loc_aliases) and job_loc != "remote":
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
