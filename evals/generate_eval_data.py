import json
import os
import random
from typing import List, Dict, Any

SEED_FILE = "scripts/data/seed_jobs.json"
QUERIES_OUT = "evals/data/queries_eval.json"
TRUST_OUT = "evals/data/trust_eval.json"

QUERY_INTENTS = [
    {"query": "backend python fastapi intern", "keywords": ["python", "fastapi", "backend"]},
    {"query": "remote golang distributed systems internship", "keywords": ["go", "golang", "remote"]},
    {"query": "bangalore machine learning pytorch intern", "keywords": ["machine learning", "pytorch", "bengaluru"]},
    {"query": "full stack react typescript node intern", "keywords": ["react", "typescript", "full stack"]},
    {"query": "gurugram backend postgres docker paid", "keywords": ["postgresql", "docker", "gurugram"]},
    {"query": "devops kubernetes terraform cloud intern", "keywords": ["kubernetes", "terraform", "devops"]},
    {"query": "mobile developer react native android", "keywords": ["react native", "mobile", "android"]},
    {"query": "data engineer spark airflow sql intern", "keywords": ["spark", "airflow", "data engineer"]},
    {"query": "hyderabad backend microservices redis", "keywords": ["redis", "microservices", "hyderabad"]},
    {"query": "pune frontend next.js tailwind intern", "keywords": ["next.js", "tailwind", "frontend"]},
    {"query": "llm agent rag semantic search intern", "keywords": ["llm", "rag", "agents", "pgvector"]},
    {"query": "remote python django rest api intern", "keywords": ["python", "django", "remote"]},
    {"query": "bengaluru go grpc kafka backend intern", "keywords": ["go", "grpc", "kafka", "bengaluru"]},
    {"query": "ai research intern nlp transformers", "keywords": ["nlp", "transformers", "pytorch"]},
    {"query": "remote cloud infrastructure aws terraform", "keywords": ["aws", "terraform", "remote"]},
    {"query": "mumbai backend engineer python intern", "keywords": ["python", "mumbai", "backend"]},
    {"query": "noida frontend developer react intern", "keywords": ["react", "noida", "frontend"]},
    {"query": "delhi ncr backend intern fastapi redis", "keywords": ["fastapi", "redis", "gurugram"]},
    {"query": "summer 2025 backend systems intern", "keywords": ["backend", "systems", "microservices"]},
    {"query": "remote sde intern paid 25k month", "keywords": ["sde intern", "remote", "python"]},
    {"query": "computer vision deep learning pytorch", "keywords": ["computer vision", "pytorch", "deep learning"]},
    {"query": "platform engineer linux docker intern", "keywords": ["docker", "linux", "platform"]},
    {"query": "bengaluru frontend intern vue typescript", "keywords": ["vue", "typescript", "bengaluru"]},
    {"query": "database engineer postgres sql optimization", "keywords": ["postgresql", "sql", "database"]},
    {"query": "gurugram full stack react node intern", "keywords": ["react", "node", "gurugram"]},
    {"query": "hyderabad ai ml engineer intern", "keywords": ["ai", "machine learning", "hyderabad"]},
    {"query": "remote golang backend developer paid", "keywords": ["golang", "remote", "backend"]},
    {"query": "pune cloud devops kubernetes aws", "keywords": ["kubernetes", "aws", "pune"]},
    {"query": "bengaluru llm agent conversational ai", "keywords": ["llm", "conversational", "agents"]},
    {"query": "remote flutter mobile engineer intern", "keywords": ["flutter", "mobile", "remote"]},
    {"query": "bengaluru backend intern spring java", "keywords": ["java", "spring", "bengaluru"]},
    {"query": "chennai sde intern python docker", "keywords": ["python", "docker", "backend"]},
    {"query": "remote generative ai prompt engineering intern", "keywords": ["generative ai", "llm", "remote"]},
    {"query": "bengaluru data platform etl pipelines", "keywords": ["etl", "spark", "data"]},
    {"query": "gurugram backend developer intern high stipend", "keywords": ["backend", "gurugram", "fastapi"]},
    {"query": "remote software engineer intern paid", "keywords": ["software engineer", "remote"]},
    {"query": "pune python fastapi postgres intern", "keywords": ["fastapi", "postgresql", "pune"]},
    {"query": "hyderabad distributed systems go intern", "keywords": ["distributed systems", "go", "hyderabad"]},
    {"query": "remote react nextjs frontend paid intern", "keywords": ["react", "next.js", "remote"]},
    {"query": "bengaluru cloud sre infrastructure intern", "keywords": ["devops", "cloud", "docker", "bengaluru"]}
]


def generate_benchmark_datasets():
    print(f"Loading jobs from {SEED_FILE}...")
    with open(SEED_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
        jobs = data.get("jobs", [])

    print(f"Loaded {len(jobs)} jobs. Building 40 ground truth queries...")
    query_benchmarks = []

    for item in QUERY_INTENTS:
        query_text = item["query"]
        keywords = item["keywords"]

        # Find relevant jobs matching all or most keywords
        matching_job_ids = []
        for j in jobs:
            text = f"{j['title']} {' '.join(j.get('skills', []))} {j.get('location', '')} {j.get('work_mode', '')} {j['description']}".lower()
            # Match count
            matches = sum(1 for kw in keywords if kw.lower() in text)
            if matches >= len(keywords) - 1:  # Allow flexible relevance
                matching_job_ids.append(j["id"])

        if len(matching_job_ids) > 10:
            matching_job_ids = matching_job_ids[:10]

        query_benchmarks.append({
            "query": query_text,
            "relevant_job_ids": matching_job_ids,
            "min_expected_matches": min(len(matching_job_ids), 3)
        })

    os.makedirs(os.path.dirname(QUERIES_OUT), exist_ok=True)
    with open(QUERIES_OUT, "w", encoding="utf-8") as f:
        json.dump(query_benchmarks, f, indent=2)
    print(f"Saved {len(query_benchmarks)} queries to {QUERIES_OUT}.")

    # Build 40 labeled listings for trust evaluation (20 genuine, 20 with red flags)
    print("Building 40 labeled listings for trust/red-flag evaluation...")
    genuine_samples = [j for j in jobs if j.get("stipend_type") == "fixed" and j.get("repost_count", 0) <= 2][:20]
    flagged_samples = [j for j in jobs if j.get("stipend_type") in ["unpaid", "performance_based"] or j.get("repost_count", 0) >= 12 or "security deposit" in j.get("description", "").lower()][:20]

    trust_benchmarks = []
    for j in genuine_samples:
        trust_benchmarks.append({
            "job": j,
            "is_scam_or_exploitative": False,
            "expected_flags": []
        })

    for j in flagged_samples:
        expected = []
        if j.get("stipend_type") == "unpaid":
            expected.append("unpaid_trap")
        if j.get("stipend_type") == "performance_based":
            expected.append("performance_only")
        if "security deposit" in j.get("description", "").lower():
            expected.append("security_deposit")
        if j.get("repost_count", 0) >= 10:
            expected.append("stale_ghost_repost")

        trust_benchmarks.append({
            "job": j,
            "is_scam_or_exploitative": True,
            "expected_flags": expected
        })

    with open(TRUST_OUT, "w", encoding="utf-8") as f:
        json.dump(trust_benchmarks, f, indent=2)
    print(f"Saved {len(trust_benchmarks)} trust evaluation listings to {TRUST_OUT}.")


if __name__ == "__main__":
    generate_benchmark_datasets()
