import json
import time
from typing import List, Dict, Any, Tuple
import numpy as np
from src.search.hybrid import hybrid_engine

QUERIES_FILE = "evals/data/queries_eval.json"


def evaluate_retrieval_mode(mode: str, queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Evaluates retrieval metrics (Recall@3, Recall@5, MRR, Latency)
    for a given search mode ('bm25', 'vector', 'hybrid_rrf').
    """
    recall_at_3_hits = 0
    recall_at_5_hits = 0
    reciprocal_ranks = []
    latencies = []

    for item in queries:
        q = item["query"]
        relevant_ids = set(item["relevant_job_ids"])
        if not relevant_ids:
            continue

        t0 = time.perf_counter()

        if mode == "bm25":
            res = hybrid_engine.search_keyword_local(q, limit=10)
            retrieved_ids = [r["job"]["id"] for r in res]
        elif mode == "vector":
            res = hybrid_engine.search_vector_local(q, limit=10)
            retrieved_ids = [r["job"]["id"] for r in res]
        elif mode == "hybrid_rrf":
            res = hybrid_engine.search_hybrid(q, limit=10)
            retrieved_ids = [r["job"]["id"] for r in res]
        else:
            raise ValueError(f"Unknown mode: {mode}")

        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)

        # Recall@3
        top_3 = set(retrieved_ids[:3])
        if top_3.intersection(relevant_ids):
            recall_at_3_hits += 1

        # Recall@5
        top_5 = set(retrieved_ids[:5])
        if top_5.intersection(relevant_ids):
            recall_at_5_hits += 1

        # MRR calculation
        rr = 0.0
        for rank, jid in enumerate(retrieved_ids, 1):
            if jid in relevant_ids:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    num_queries = max(len(queries), 1)
    return {
        "mode": mode,
        "queries_tested": num_queries,
        "recall_at_3": round(recall_at_3_hits / num_queries, 3),
        "recall_at_5": round(recall_at_5_hits / num_queries, 3),
        "mrr": round(float(np.mean(reciprocal_ranks)), 3),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2)
    }


def run_retrieval_benchmarks() -> List[Dict[str, Any]]:
    print("Running 40-query Retrieval Benchmark Suite...")
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        queries = json.load(f)

    # Warm up engine
    hybrid_engine._ensure_local_embeddings()

    modes = ["bm25", "vector", "hybrid_rrf"]
    results = []

    for mode in modes:
        print(f"Evaluating mode: {mode.upper()}...")
        metrics = evaluate_retrieval_mode(mode, queries)
        results.append(metrics)

    print("\n" + "="*80)
    print("RETRIEVAL EVALUATION RESULTS (40 Hand-Labeled Indian CS Student Queries)")
    print("="*80)
    print(f"{'Retrieval Architecture':<25} | {'Recall@3':<10} | {'Recall@5':<10} | {'MRR':<8} | {'p50 (ms)':<10} | {'p95 (ms)'}")
    print("-" * 80)
    for r in results:
        name_map = {
            "bm25": "Pure Keyword (BM25)",
            "vector": "Dense Vector (Cosine)",
            "hybrid_rrf": "Hybrid Search (RRF)"
        }
        print(f"{name_map[r['mode']]:<25} | {r['recall_at_3']:<10} | {r['recall_at_5']:<10} | {r['mrr']:<8} | {r['latency_p50_ms']:<10} | {r['latency_p95_ms']}")
    print("="*80 + "\n")

    return results


if __name__ == "__main__":
    run_retrieval_benchmarks()
