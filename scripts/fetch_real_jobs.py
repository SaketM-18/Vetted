import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import List, Dict, Any

from src.ingest.ats_client import ats_client

GREENHOUSE_BOARDS = [
    "postman",
    "browserstack",
    "canonical",
    "gitlab",
    "figma",
    "discord",
    "coinbase",
    "airtable",
    "databricks",
    "anthropic",
    "razorpay",
    "groww",
    "stripe",
    "duolingo",
    "airbnb",
    "phonepe",
    "chargebee",
    "freshworks",
    "meesho",
]

LEVER_BOARDS = [
    "spotify",
    "palantir",
    "zoox",
    "cred",
    "atlassian",
]

ASHBY_BOARDS = [
    "linear",
    "notion",
    "ramp",
    "replit",
    "perplexity",
    "vercel",
    "openai",
]

TECH_ROLE_KEYWORDS = (
    "engineer", "developer", "intern", "trainee", "apprentice", "software", "backend", "frontend",
    "full stack", "fullstack", "machine learning", "ai", "data", "devops",
    "sre", "cloud", "mobile", "platform", "ml", "python", "react", "golang",
    "product", "business", "strategy", "operations", "analyst", "management", "finance", "design"
)


def is_relevant_tech_role(job: Dict[str, Any]) -> bool:
    title = job.get("title", "").lower()
    return any(kw in title for kw in TECH_ROLE_KEYWORDS)


def fetch_all_real_jobs(output_path: str = "scripts/data/real_jobs.json") -> Dict[str, Any]:
    """Fetches real, live tech job postings from public ATS & job APIs."""
    tasks = []
    all_jobs: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for b in GREENHOUSE_BOARDS:
            tasks.append((f"greenhouse:{b}", pool.submit(ats_client.fetch_greenhouse_jobs, b)))
        for b in LEVER_BOARDS:
            tasks.append((f"lever:{b}", pool.submit(ats_client.fetch_lever_jobs, b)))
        for b in ASHBY_BOARDS:
            tasks.append((f"ashby:{b}", pool.submit(ats_client.fetch_ashby_jobs, b)))
        tasks.append(("remotive", pool.submit(ats_client.fetch_remotive_jobs, 120)))
        tasks.append(("arbeitnow", pool.submit(ats_client.fetch_arbeitnow_jobs, 2)))

        for name, fut in tasks:
            try:
                res = fut.result(timeout=20)
                filtered = [j for j in res if is_relevant_tech_role(j)]
                if filtered:
                    source_counts[name] = len(filtered)
                    all_jobs.extend(filtered)
                    print(f"  [OK] {name:<25} -> {len(filtered)} tech roles")
            except Exception as e:
                print(f"  [SKIP] {name:<25} -> {e}")

    # Deduplicate by application_url or (company, title)
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for j in all_jobs:
        key = j.get("application_url") or (j.get("company_name", "").lower(), j.get("title", "").lower())
        if key not in seen:
            seen.add(key)
            deduped.append(j)

    payload = {
        "metadata": {
            "total_jobs": len(deduped),
            "sources": source_counts,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
        },
        "jobs": deduped,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {len(deduped)} real, live tech jobs to {output_path}")
    return payload


if __name__ == "__main__":
    print("Fetching real, live job postings from public ATS & job APIs...")
    fetch_all_real_jobs()
